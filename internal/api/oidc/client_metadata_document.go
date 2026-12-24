package oidc

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/zitadel/oidc/v3/pkg/oidc"
	"golang.org/x/net/idna"
	"golang.org/x/sync/singleflight"

	"github.com/zitadel/zitadel/internal/api/authz"
	"github.com/zitadel/zitadel/internal/cache"
	"github.com/zitadel/zitadel/internal/cache/connector"
	"github.com/zitadel/zitadel/internal/domain"
	"github.com/zitadel/zitadel/internal/query"
)

// Client ID Metadata Document (CIMD) support. A client_id that is an absolute HTTPS URL is
// treated as a pointer to a document of client metadata (the same shape as an RFC 7591
// registration request). The document is fetched, validated and the client is treated as an
// ephemeral client without any database entry.
//
// Redirects and hosted keys are bound to the document origin, with explicit handling for
// native loopback redirects and Google's fixed Gemini callback and key hosts. CIMD clients
// never run in dev mode and do not use client secrets or redirect wildcards. The document is
// fetched through the shared SSRF-safe HTTP client, which checks destinations at dial time.
//
// The fetch happens inline on the public, unauthenticated authorization endpoint, so it is
// guarded against amplification: concurrent resolutions of the same client_id are collapsed
// with a singleflight group, and failures are negatively cached for a short floor so a
// repeated unresolvable client_id does not trigger an outbound request on every call.

const (
	// clientIDMetadataMaxBodyBytes bounds the size of a fetched Client ID Metadata Document.
	clientIDMetadataMaxBodyBytes = 100 * 1024
	// clientIDMetadataFetchTimeout bounds a single document fetch. It is intentionally
	// tighter than the shared HTTP client timeout, as the fetch happens inline on the
	// authorization and token endpoints.
	clientIDMetadataFetchTimeout = 5 * time.Second
	// clientIDMetadataMaxCacheTTL caps how long a fetched document is cached, regardless of
	// the Cache-Control or Expires headers the document is served with. It is the authoritative
	// upper bound; the Caches.ClientIDMetadataDocuments.MaxAge config is a second, independent
	// ceiling and should be kept in sync.
	clientIDMetadataMaxCacheTTL = 15 * time.Minute
	// clientIDMetadataNegativeTTL is how long a failed resolution is cached, so a repeated
	// unresolvable client_id on the public authorize endpoint collapses to one fetch per window.
	clientIDMetadataNegativeTTL = time.Minute
)

// clientIDMetadataDocumentEnabled reports whether the client_id should be resolved as a
// Client ID Metadata Document: the instance security settings must enable it and the client_id
// must look like a CIMD URL.
// ClientIDMetadataDocumentEnabled reports whether clientID is resolved as a Client ID
// Metadata Document client on this instance. Such clients have no stored application or
// project, so project permission checks do not apply to them.
func ClientIDMetadataDocumentEnabled(ctx context.Context, clientID string) bool {
	return clientIDMetadataDocumentEnabled(ctx, clientID)
}

func clientIDMetadataDocumentEnabled(ctx context.Context, clientID string) bool {
	return authz.GetInstance(ctx).EnableClientIDMetadataDocument() && looksLikeClientIDMetadataURL(clientID)
}

// looksLikeClientIDMetadataURL reports whether the client_id should be resolved as a Client
// ID Metadata Document. A regular ZITADEL client_id is a numeric snowflake (optionally
// suffixed) and is never an absolute HTTPS URL, so this branch is unambiguous.
func looksLikeClientIDMetadataURL(clientID string) bool {
	u, err := url.Parse(clientID)
	return err == nil && u.IsAbs() && strings.EqualFold(u.Scheme, "https") && u.Host != ""
}

type clientIDMetadataCacheIndex int

const (
	clientIDMetadataCacheIndexUnspecified clientIDMetadataCacheIndex = iota
	clientIDMetadataCacheIndexURL
)

// clientIDMetadataCacheEntry caches the outcome of a resolution. A nil Client marks a
// negatively cached (failed) resolution. The per-entry Expiry is honored by the resolver on
// read, on top of the cache's own max age, so the document's own Cache-Control or Expires
// lifetime is respected and capped.
type clientIDMetadataCacheEntry struct {
	Key    string            `json:"key"`
	Client *query.OIDCClient `json:"client,omitempty"`
	Expiry time.Time         `json:"expiry"`
}

// Keys implements cache.Entry.
func (e *clientIDMetadataCacheEntry) Keys(index clientIDMetadataCacheIndex) []string {
	if index == clientIDMetadataCacheIndexURL {
		return []string{e.Key}
	}
	return nil
}

func clientIDMetadataCacheKey(instanceID, clientID string) string {
	return instanceID + "|" + clientID
}

// StartClientIDMetadataDocumentCache starts the cache that holds resolved Client ID Metadata
// Documents. The cached entry type wraps a *query.OIDCClient, so it stays in this package
// rather than a domain sub-package (unlike the federated logout cache) to avoid a domain to
// query dependency; the cache is therefore constructed here instead of exposing its element
// types from the package API.
func StartClientIDMetadataDocumentCache(background context.Context, conf *cache.Config, connectors connector.Connectors) (cache.Cache[clientIDMetadataCacheIndex, string, *clientIDMetadataCacheEntry], error) {
	return connector.StartCache[clientIDMetadataCacheIndex, string, *clientIDMetadataCacheEntry](
		background,
		[]clientIDMetadataCacheIndex{clientIDMetadataCacheIndexURL},
		cache.PurposeClientIDMetadataDocument,
		conf,
		connectors,
	)
}

// clientIDMetadataResolver fetches and validates Client ID Metadata Documents and turns them
// into ephemeral, in-memory OIDC clients. It reuses the shared SSRF-safe HTTP client and the
// generic cache; it never touches the database.
type clientIDMetadataResolver struct {
	httpClient          *http.Client
	cache               cache.Cache[clientIDMetadataCacheIndex, string, *clientIDMetadataCacheEntry]
	group               singleflight.Group
	accessTokenLifetime time.Duration
	idTokenLifetime     time.Duration
	logger              *slog.Logger
}

func newClientIDMetadataResolver(
	httpClient *http.Client,
	documentCache cache.Cache[clientIDMetadataCacheIndex, string, *clientIDMetadataCacheEntry],
	accessTokenLifetime, idTokenLifetime time.Duration,
	logger *slog.Logger,
) *clientIDMetadataResolver {
	if logger == nil {
		logger = slog.Default()
	}
	return &clientIDMetadataResolver{
		httpClient:          httpClient,
		cache:               documentCache,
		accessTokenLifetime: accessTokenLifetime,
		idTokenLifetime:     idTokenLifetime,
		logger:              logger,
	}
}

// ResolveClient returns the synthetic public OIDC client described by the Client ID Metadata
// Document located at clientID, which must be an absolute HTTPS URL. A valid cache entry
// (positive or negative) is served without a fetch; otherwise the document is fetched,
// validated and cached. Concurrent resolutions of the same client_id share a single fetch.
// Any fetch or validation failure is reported as an invalid_client error.
//
// The shared resolution deliberately does not inherit the caller's cancellation. It is started
// by whichever request happens to miss the cache first, but its result is shared, so binding it
// to that one request would let a single client disconnect abort the fetch for every waiter and,
// worse, store the resulting failure as a negative cache entry that blocks the client_id for
// everyone until it expires. context.WithoutCancel keeps the values (instance, features,
// tracing) the resolution needs; the fetch stays bounded by clientIDMetadataFetchTimeout, so
// detaching cannot leak a request that runs forever. Each caller still waits on its own
// context, so a disconnected caller returns immediately instead of blocking on the shared work.
func (r *clientIDMetadataResolver) ResolveClient(ctx context.Context, instanceID, clientID string) (*query.OIDCClient, error) {
	key := clientIDMetadataCacheKey(instanceID, clientID)
	if client, negative, ok := r.cached(ctx, key); ok {
		if negative {
			return nil, r.invalidClient(ctx, nil, "client id metadata document could not be resolved")
		}
		return client, nil
	}
	resolveCtx := context.WithoutCancel(ctx)
	results := r.group.DoChan(key, func() (any, error) {
		return r.resolveAndCache(resolveCtx, clientID, key)
	})
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case result := <-results:
		if result.Err != nil {
			return nil, result.Err
		}
		return result.Val.(*query.OIDCClient), nil
	}
}

func (r *clientIDMetadataResolver) resolveAndCache(ctx context.Context, clientID, key string) (*query.OIDCClient, error) {
	client, ttl, err := r.fetchAndValidate(ctx, clientID)
	if err != nil {
		// Negatively cache the failure for a short floor so a repeated unresolvable client_id
		// on the public authorize endpoint does not trigger an outbound request every time.
		r.cacheSet(ctx, key, nil, clientIDMetadataNegativeTTL)
		return nil, err
	}
	if ttl > 0 {
		r.cacheSet(ctx, key, client, ttl)
	}
	return client, nil
}

// cached returns the cached resolution for key, if any is still valid. negative is true when
// the entry records a failed resolution. The returned client must be treated as immutable: it
// is shared across requests (the in-memory connector hands back the stored pointer).
func (r *clientIDMetadataResolver) cached(ctx context.Context, key string) (client *query.OIDCClient, negative, ok bool) {
	if r.cache == nil {
		return nil, false, false
	}
	entry, found := r.cache.Get(ctx, clientIDMetadataCacheIndexURL, key)
	if !found || entry == nil {
		return nil, false, false
	}
	if time.Now().After(entry.Expiry) {
		_ = r.cache.Invalidate(ctx, clientIDMetadataCacheIndexURL, key)
		return nil, false, false
	}
	return entry.Client, entry.Client == nil, true
}

func (r *clientIDMetadataResolver) cacheSet(ctx context.Context, key string, client *query.OIDCClient, ttl time.Duration) {
	if r.cache == nil {
		return
	}
	r.cache.Set(ctx, &clientIDMetadataCacheEntry{
		Key:    key,
		Client: client,
		Expiry: time.Now().Add(ttl),
	})
}

func (r *clientIDMetadataResolver) fetchAndValidate(ctx context.Context, clientID string) (*query.OIDCClient, time.Duration, error) {
	clientURL, err := url.Parse(clientID)
	if err != nil || !clientURL.IsAbs() || !strings.EqualFold(clientURL.Scheme, "https") || clientURL.Host == "" {
		return nil, 0, r.invalidClient(ctx, err, "client_id is not a valid https url")
	}

	fetchCtx, cancel := context.WithTimeout(ctx, clientIDMetadataFetchTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(fetchCtx, http.MethodGet, clientID, nil)
	if err != nil {
		return nil, 0, r.invalidClient(ctx, err, "client id metadata document request could not be built")
	}
	req.Header.Set("Accept", "application/json")

	resp, err := r.httpClient.Do(req)
	if err != nil {
		// The SSRF-safe client blocks loopback, private, link-local and cloud-metadata
		// addresses at dial time, so a blocked target surfaces here as a transport error.
		return nil, 0, r.invalidClient(ctx, err, "client id metadata document could not be fetched")
	}
	defer func() {
		_ = resp.Body.Close()
	}()
	if geminiClientID(clientID) != "" && (resp.Request == nil || resp.Request.URL.String() != clientID) {
		return nil, 0, r.invalidClient(ctx, nil, "Gemini client metadata must be served from its published URL")
	}
	if resp.StatusCode != http.StatusOK {
		return nil, 0, r.invalidClient(ctx, nil, "client id metadata document could not be fetched")
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, clientIDMetadataMaxBodyBytes+1))
	if err != nil {
		return nil, 0, r.invalidClient(ctx, err, "client id metadata document could not be read")
	}
	if int64(len(body)) > clientIDMetadataMaxBodyBytes {
		return nil, 0, r.invalidClient(ctx, nil, "client id metadata document is too large")
	}

	var doc clientRegistrationRequest
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, 0, r.invalidClient(ctx, err, "client id metadata document could not be parsed")
	}

	client, err := r.documentToClient(ctx, clientID, clientURL, &doc)
	if err != nil {
		return nil, 0, err
	}
	return client, cacheTTLFromResponse(resp.Header, clientIDMetadataMaxCacheTTL), nil
}

// documentToClient maps a validated metadata document to a synthetic OIDC client.
// RFC 7591 conversion validates grant, response and application types before the client
// is returned with its allowed redirects and authentication method.
func (r *clientIDMetadataResolver) documentToClient(ctx context.Context, clientID string, clientURL *url.URL, doc *clientRegistrationRequest) (*query.OIDCClient, error) {
	// Only a published key set with a known binding to the client_id is accepted.
	if len(doc.JWKs) > 0 {
		return nil, r.invalidClient(ctx, nil, "inline jwks are not supported for client id metadata documents")
	}
	// Supported auth methods: none (Claude, Codex, Claude Code) and private_key_jwt with a
	// same-origin jwks_uri (ChatGPT publishes token_endpoint_auth_method private_key_jwt and
	// jwks_uri https://chatgpt.com/oauth/jwks.json). A client secret is never accepted: a
	// client_id that is a public URL cannot safely be associated with one. An empty value
	// defaults to none.
	authMethod := domain.OIDCAuthMethodTypeNone
	jwksURI := ""
	googleID := geminiClientID(clientID)
	googleKeys := strings.TrimSpace(doc.JWKsURI) == geminiJWKSURI
	switch doc.TokenEndpointAuthMethod {
	case "", "none":
		if doc.JWKsURI != "" {
			return nil, r.invalidClient(ctx, nil, "jwks_uri requires token_endpoint_auth_method private_key_jwt")
		}
	case "private_key_jwt":
		if doc.JWKsURI == "" {
			return nil, r.invalidClient(ctx, nil, "private_key_jwt requires a jwks_uri")
		}
		if googleKeys {
			if googleID == "" || doc.JWKsURI != geminiJWKSURI || doc.TokenEndpointAuthSigningAlg != "RS256" {
				return nil, r.invalidClient(ctx, nil, "Google's key set requires a Gemini client document using RS256")
			}
		} else if !sameOrigin(clientURL, doc.JWKsURI) {
			return nil, r.invalidClient(ctx, nil, "jwks_uri must share the client_id origin")
		}
		authMethod = domain.OIDCAuthMethodTypePrivateKeyJWT
		jwksURI = strings.TrimSpace(doc.JWKsURI)
	default:
		return nil, r.invalidClient(ctx, nil, "only token_endpoint_auth_method none or private_key_jwt is supported for client id metadata documents")
	}
	applicationType, regErr := registrationApplicationTypeToDomain(doc.ApplicationType, doc.RedirectURIs)
	if regErr != nil {
		return nil, r.invalidClient(ctx, regErr, regErr.ErrorDescription)
	}
	// Unlike registration, a metadata document is published once for every authorization
	// server, so it may list grant types this server does not offer (claude.ai lists
	// urn:ietf:params:oauth:grant-type:jwt-bearer). Those are ignored instead of rejecting the
	// client; a document without any supported grant type is still rejected.
	docGrantTypes := supportedCIMDGrantTypes(doc.GrantTypes)
	if len(doc.GrantTypes) > 0 && len(docGrantTypes) == 0 {
		return nil, r.invalidClient(ctx, nil, "no supported grant_type in client id metadata document")
	}
	grantTypes, regErr := registrationGrantTypesToDomain(docGrantTypes)
	if regErr != nil {
		return nil, r.invalidClient(ctx, regErr, regErr.ErrorDescription)
	}
	responseTypes, regErr := registrationResponseTypesToDomain(doc.ResponseTypes)
	if regErr != nil {
		return nil, r.invalidClient(ctx, regErr, regErr.ErrorDescription)
	}

	// Web redirects are same-origin unless the exact Gemini client, key and callback match.
	// Native clients (Codex CLI and
	// Claude Code publish documents with http://127.0.0.1 and http://localhost callbacks) may
	// also use loopback redirect URIs, as RFC 8252 section 7.3 allows; the loopback port is
	// matched loosely by the OIDC library for native clients. A remote site cannot receive a
	// loopback redirect, so this does not widen where codes can be delivered.
	// Without application_type, a document whose redirect URIs are all loopback (Claude Code
	// publishes http://localhost/callback and http://127.0.0.1/callback) can only be a native
	// client, so it is treated as one.
	if doc.ApplicationType == "" {
		if all := trimSpaceSlice(doc.RedirectURIs); len(all) > 0 && len(loopbackURIs(all)) == len(all) {
			applicationType = domain.OIDCApplicationTypeNative
		}
	}
	if applicationType != domain.OIDCApplicationTypeNative {
		applicationType = domain.OIDCApplicationTypeWeb
	}
	redirectURIs := originMatchedURIs(clientURL, doc.RedirectURIs)
	if googleKeys {
		if applicationType != domain.OIDCApplicationTypeWeb {
			return nil, r.invalidClient(ctx, nil, "Gemini client metadata must describe a web client")
		}
		redirectURIs = geminiRedirectURIs(googleID, doc.RedirectURIs)
	} else if applicationType == domain.OIDCApplicationTypeNative {
		redirectURIs = append(redirectURIs, loopbackURIs(doc.RedirectURIs)...)
	}
	if len(redirectURIs) == 0 {
		return nil, r.invalidClient(ctx, nil, "no redirect_uri matches the client_id origin")
	}
	postLogoutRedirectURIs := originMatchedURIs(clientURL, doc.PostLogoutRedirectURIs)

	if compliance := domain.GetOIDCV1Compliance(&applicationType, grantTypes, &authMethod, redirectURIs); compliance.NoneCompliant {
		return nil, r.invalidClient(ctx, nil, "the client id metadata document is not compliant")
	}

	return &query.OIDCClient{
		InstanceID:      authz.GetInstance(ctx).InstanceID(),
		ClientID:        clientID,
		State:           domain.AppStateActive,
		RedirectURIs:    redirectURIs,
		ResponseTypes:   responseTypes,
		GrantTypes:      grantTypes,
		ApplicationType: applicationType,
		AuthMethodType:  authMethod,
		JWKSURI:         jwksURI,
		// PostLogoutRedirectURIs are origin matched as well so they cannot point off-origin.
		PostLogoutRedirectURIs: postLogoutRedirectURIs,
		IsDevMode:              false,
		AccessTokenType:        domain.OIDCTokenTypeBearer,
		// No project: CIMD clients are ephemeral and carry no project roles. The token flow
		// already tolerates an empty project id.
		ProjectID: "",
		Settings: &query.OIDCSettings{
			AccessTokenLifetime: r.accessTokenLifetime,
			IdTokenLifetime:     r.idTokenLifetime,
		},
	}, nil
}

const geminiDocumentPrefix = "https://accountlinking.google.com/clientidmetadata/user_bound_provider/"
const geminiJWKSURI = "https://www.gstatic.com/account-linking/.well-known/client-assertion-signature-verification-key.json"

var geminiIDPattern = regexp.MustCompile(`^user_bound_custom-mcp-[A-Za-z0-9_-]+$`)

// Google's metadata, signing keys and callbacks are hosted on distinct origins.
// Compare full callback strings and bind their ID to the published document.
func geminiClientID(clientID string) string {
	id, ok := strings.CutPrefix(clientID, geminiDocumentPrefix)
	if !ok || !geminiIDPattern.MatchString(id) {
		return ""
	}
	return id
}

func geminiRedirectURIs(id string, uris []string) []string {
	var matched []string
	for _, raw := range uris {
		for _, host := range []string{
			"oauth-redirect.googleusercontent.com",
			"oauth-redirect-sandbox.googleusercontent.com",
			"oauth-redirect-test.googleusercontent.com",
		} {
			if raw == "https://"+host+"/r/"+id || raw == "https://"+host+"/a/"+id {
				matched = append(matched, raw)
			}
		}
	}
	return matched
}

// invalidClient is the single funnel for every resolution failure. They are all reported to the
// caller as invalid_client, because at this layer an unreachable or malformed document is not
// distinguishable from an unknown client and both mean the same thing to the client: this
// client_id does not resolve.
//
// The underlying cause is logged so an operator can tell a client-side problem (bad document,
// origin mismatch) from an instance-side one (egress broken, denylist too wide), which the
// invalid_client answer alone hides. It is logged at debug level: the resolution happens on the
// public, unauthenticated authorize endpoint, so the client_id is attacker controlled and a
// higher level would let anyone fill the logs.
func (r *clientIDMetadataResolver) invalidClient(ctx context.Context, parent error, description string) error {
	r.logger.DebugContext(ctx, "client id metadata document not resolved",
		"instanceID", authz.GetInstance(ctx).InstanceID(),
		"reason", description,
		"err", parent,
	)
	// description is passed as an argument rather than as the format string: some
	// descriptions are derived from attacker-controlled document fields and could contain
	// formatting verbs.
	return oidc.ErrInvalidClient().
		WithParent(parent).
		WithReturnParentToClient(authz.GetFeatures(ctx).DebugOIDCParentError).
		WithDescription("%s", description)
}

// originMatchedURIs returns the subset of uris whose origin (scheme, host, port) exactly
// matches the client_id URL. This is the CIMD trust anchor: a document can only authorize
// redirects back to the origin that serves it.
func originMatchedURIs(clientURL *url.URL, uris []string) []string {
	matched := make([]string, 0, len(uris))
	for _, raw := range trimSpaceSlice(uris) {
		if sameOrigin(clientURL, raw) {
			matched = append(matched, raw)
		}
	}
	if len(matched) == 0 {
		return nil
	}
	return matched
}

// sameOrigin reports whether rawURI is absolute and shares the exact origin of clientURL.
// The scheme comparison is case-insensitive, the host is compared in lower-case ASCII
// (punycode) form, and the port is normalized to the scheme default. Only the origin is
// compared; any userinfo, path or query on the redirect URI is ignored, which is safe because
// it does not change the destination origin.
func sameOrigin(clientURL *url.URL, rawURI string) bool {
	u, err := url.Parse(rawURI)
	if err != nil || !u.IsAbs() {
		return false
	}
	// A redirect URI with embedded credentials is rejected: it is non-standard and only
	// invites confusion, while the origin it points to is unchanged.
	if u.User != nil {
		return false
	}
	if !strings.EqualFold(u.Scheme, clientURL.Scheme) {
		return false
	}
	return normalizedHostPort(u) == normalizedHostPort(clientURL)
}

func normalizedHostPort(u *url.URL) string {
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if ascii, err := idna.Lookup.ToASCII(host); err == nil {
		host = ascii
	}
	port := u.Port()
	if port == "" {
		port = defaultPortForScheme(u.Scheme)
	}
	return host + ":" + port
}

func defaultPortForScheme(scheme string) string {
	switch strings.ToLower(scheme) {
	case "https":
		return "443"
	case "http":
		return "80"
	default:
		return ""
	}
}

// cacheTTLFromResponse derives a cache lifetime from the response Cache-Control and Expires
// headers, capped at max. A no-store or no-cache directive disables caching (returns 0). When
// no caching information is present the lifetime defaults to max.
func cacheTTLFromResponse(header http.Header, max time.Duration) time.Duration {
	cacheControl := strings.ToLower(header.Get("Cache-Control"))
	if strings.Contains(cacheControl, "no-store") || strings.Contains(cacheControl, "no-cache") {
		return 0
	}
	if maxAge, ok := maxAgeFromCacheControl(cacheControl); ok {
		if maxAge <= 0 {
			return 0
		}
		return capDuration(maxAge, max)
	}
	if expires := header.Get("Expires"); expires != "" {
		if t, err := http.ParseTime(expires); err == nil {
			ttl := time.Until(t)
			if ttl <= 0 {
				return 0
			}
			return capDuration(ttl, max)
		}
	}
	return max
}

func maxAgeFromCacheControl(cacheControl string) (time.Duration, bool) {
	for _, directive := range strings.Split(cacheControl, ",") {
		directive = strings.TrimSpace(directive)
		value, ok := strings.CutPrefix(directive, "max-age=")
		if !ok {
			continue
		}
		seconds, err := strconv.Atoi(strings.TrimSpace(value))
		if err != nil {
			return 0, false
		}
		return time.Duration(seconds) * time.Second, true
	}
	return 0, false
}

func capDuration(d, max time.Duration) time.Duration {
	if d > max {
		return max
	}
	return d
}

// supportedCIMDGrantTypes keeps the grant types registrationGrantTypesToDomain understands.
func supportedCIMDGrantTypes(grantTypes []string) []string {
	kept := make([]string, 0, len(grantTypes))
	for _, grantType := range grantTypes {
		if _, regErr := registrationGrantTypesToDomain([]string{grantType}); regErr == nil {
			kept = append(kept, grantType)
		}
	}
	return kept
}

// loopbackURIs keeps http redirect URIs on a loopback host (localhost, 127.0.0.1, ::1).
func loopbackURIs(uris []string) []string {
	kept := make([]string, 0, len(uris))
	for _, raw := range trimSpaceSlice(uris) {
		u, err := url.Parse(raw)
		if err != nil || !strings.EqualFold(u.Scheme, "http") {
			continue
		}
		switch strings.ToLower(u.Hostname()) {
		case "localhost", "127.0.0.1", "::1":
			kept = append(kept, raw)
		}
	}
	return kept
}
