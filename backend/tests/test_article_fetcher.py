from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.agents.digestor.base import NormalizedPayload
from backend.agents.librarian import articles
from backend.app.core.config import Settings


ARTICLE_HTML = """
<!doctype html>
<html>
  <head>
    <meta property="og:title" content="Useful AI Article" />
    <meta property="og:image" content="/images/useful-ai.jpg" />
  </head>
  <body>
    <nav>Subscribe now</nav>
    <article>
      <h1>Useful AI Article</h1>
      <p>This is a substantial paragraph about an AI system and how it changes product workflows for operators.</p>
      <p>Another substantial paragraph explains the deployment details, customer impact, and technical constraints in practical language.</p>
      <p>The final substantial paragraph provides enough detail for extraction to treat this page as a readable article.</p>
      <p>Additional context makes the article long enough to pass the readable text threshold for the fetcher.</p>
      <p>More context covers examples, caveats, and implementation notes for a product manager audience.</p>
    </article>
  </body>
</html>
"""


class FakeResponse:
    status_code = 200
    headers = {"content-type": "text/html; charset=utf-8"}
    text = ARTICLE_HTML
    url = "https://example.com/final-article"


class ShortResponse:
    status_code = 200
    headers = {"content-type": "text/html; charset=utf-8"}
    text = "<html><body><article><h1>Short AI item</h1><p>Too short to be considered a readable article.</p></article></body></html>"
    url = "https://example.com/short"


def router_result_for(response) -> articles.RouterScrapeResult:
    """Build a RouterScrapeResult from a legacy fake HTTP response."""
    return articles.RouterScrapeResult(
        html=response.text,
        title="Useful AI Article",
        served_by="firecrawl",
    )


def test_fetch_articles_degrades_to_markdown_when_html_empty(monkeypatch):
    """Tavily-served fallback: no html → markdown used as article text."""
    markdown = (
        "# Useful AI Article\n\n"
        "This is a substantial paragraph about an AI system and how it changes product workflows. "
        "Another substantial paragraph explains the deployment details, customer impact, and constraints. "
        "The final substantial paragraph provides enough detail for extraction to treat this as readable. "
        "Additional context makes the article long enough to pass the readable text threshold. "
        "More context covers examples, caveats, and implementation notes for a product manager audience."
    )

    async def fake_router_scrape(_url):
        return articles.RouterScrapeResult(
            html="",
            markdown=markdown,
            title="Useful AI Article",
            served_by="tavily",
        )

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/article",
        metadata={"link_text": "Useful AI Article"},
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    assert results[0].status == "fetched"
    assert "substantial paragraph about an AI system" in results[0].text
    assert results[0].title == "Useful AI Article"


def test_fetch_articles_markdown_degradation_still_respects_thin_content(monkeypatch):
    """Markdown degradation path still applies the 450-char threshold."""
    async def fake_router_scrape(_url):
        return articles.RouterScrapeResult(
            html="",
            markdown="# Short AI item\n\nToo short to be considered a readable article.",
            title="Short AI item",
            served_by="tavily",
        )

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/short-md",
        raw_text="Newsletter context explains that this link is about local model benchmarks.",
        metadata={"link_text": "Short AI item", "parent_subject": "Local model benchmarks"},
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    assert results[0].status == "no_content"
    assert "too short" in (results[0].error or "")


def test_fetch_articles_router_empty_response_is_no_content(monkeypatch):
    async def fake_router_scrape(_url):
        return articles.RouterScrapeResult(html="", markdown="", served_by="firecrawl")

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/empty",
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    assert results[0].status == "no_content"
    assert "neither html nor markdown" in (results[0].error or "")


def _router_settings(**overrides) -> Settings:
    """Settings with the router transport fields set; rest minimal."""
    base = dict(
        home_dir=Path("/tmp"),
        data_dir=Path("/tmp/md-data"),
        secrets_dir=Path("/tmp/md-secrets"),
        database_path=Path("/tmp/md.db"),
        gmail_client_secret_path=Path("/tmp/gmail-client.json"),
        gmail_credentials_path=Path("/tmp/gmail-creds.json"),
        gmail_oauth_state_path=Path("/tmp/gmail-oauth.json"),
        model_settings_path=Path("/tmp/models.json"),
        brief_settings_path=Path("/tmp/brief.json"),
    )
    base.update(overrides)
    return Settings(**base)


def test_router_scrape_posts_to_native_endpoint(monkeypatch):
    """The transport helper hits :8101/web_scrape with router-owned auth."""
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "url": "https://example.com",
                "title": "Example Domain",
                "markdown": "# Example\n\nBody.",
                "html": "<html><body>Body</body></html>",
                "served_by": "firecrawl",
            }

    class FakeClient:
        async def post(self, url, *, headers, json, timeout):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            captured["timeout"] = timeout
            return FakeResponse()

    monkeypatch.setattr(
        articles,
        "shared_async_client",
        lambda **kwargs: FakeClient(),
    )
    monkeypatch.setattr(
        articles,
        "get_settings",
        lambda: _router_settings(
            web_search_router_base_url="http://127.0.0.1:8101",
            web_search_router_api_key="test-router-key",
            web_search_router_client_id="morning-dispatch",
        ),
    )

    result = asyncio.run(articles.router_scrape("https://example.com"))

    assert captured["url"] == "http://127.0.0.1:8101/web_scrape"
    assert captured["headers"]["Authorization"] == "Bearer test-router-key"
    assert captured["headers"]["X-Router-Client"] == "morning-dispatch"
    assert captured["json"] == {
        "req": {"url": "https://example.com", "formats": ["html", "markdown"]}
    }
    assert result.html == "<html><body>Body</body></html>"
    assert result.markdown.startswith("# Example")
    assert result.served_by == "firecrawl"


def test_router_scrape_raises_on_http_error(monkeypatch):
    class FakeResponse:
        status_code = 502

    class FakeClient:
        async def post(self, *_args, **_kwargs):
            return FakeResponse()

    monkeypatch.setattr(articles, "shared_async_client", lambda **kwargs: FakeClient())
    monkeypatch.setattr(
        articles,
        "get_settings",
        lambda: _router_settings(
            web_search_router_base_url="http://127.0.0.1:8101",
            web_search_router_api_key="test-router-key",
        ),
    )

    with pytest.raises(articles.RouterScrapeError, match="HTTP 502"):
        asyncio.run(articles.router_scrape("https://example.com"))


def test_router_scrape_requires_config(monkeypatch):
    monkeypatch.setattr(
        articles,
        "get_settings",
        lambda: _router_settings(web_search_router_base_url="", web_search_router_api_key=None),
    )

    with pytest.raises(articles.RouterScrapeError, match="base URL"):
        asyncio.run(articles.router_scrape("https://example.com"))


def test_fetch_cache_stores_router_response_shape(monkeypatch, tmp_path):
    """Cache v2: html+markdown+title+served_by; v1 raw-HTML entries still read."""
    monkeypatch.setattr(articles, "_fetch_cache_dir", lambda: tmp_path)
    url = "https://example.com/cache-shape"
    fetched = articles.RouterScrapeResult(
        html="<html><body>cached body</body></html>",
        markdown="# Cached\n\nBody.",
        title="Cached Title",
        served_by="firecrawl",
    )
    articles._write_fetch_cache(url, url, fetched)

    final_url, read_back = articles._read_fetch_cache(url, ttl_seconds=3600)  # type: ignore[misc]
    assert final_url == url
    assert read_back.html == fetched.html  # type: ignore[union-attr]
    assert read_back.markdown == fetched.markdown  # type: ignore[union-attr]
    assert read_back.title == "Cached Title"  # type: ignore[union-attr]
    assert read_back.served_by == "firecrawl"  # type: ignore[union-attr]

    # v1 entry (raw HTML only) still reads back with empty markdown/served_by.
    import json as _json

    v1_path = articles._fetch_cache_path("https://example.com/v1-entry")
    v1_path.write_text(
        _json.dumps({"cached_at": __import__("time").time(), "final_url": url, "html": "<html>v1</html>"}),
        encoding="utf-8",
    )
    v1_final, v1_read = articles._read_fetch_cache("https://example.com/v1-entry", ttl_seconds=3600)  # type: ignore[misc]
    assert v1_read.html == "<html>v1</html>"  # type: ignore[union-attr]
    assert v1_read.markdown == ""  # type: ignore[union-attr]
    assert v1_read.served_by == "cache"  # type: ignore[union-attr]


def test_extract_article_prefers_article_content():
    extracted = articles.extract_article(ARTICLE_HTML, "https://example.com/final-article")

    assert extracted.title == "Useful AI Article"
    assert "substantial paragraph about an AI system" in extracted.text
    assert "Subscribe now" not in extracted.text
    assert extracted.image_url == "https://example.com/images/useful-ai.jpg"
    assert extracted.image_source == "og:image"


def test_extract_article_harvests_published_date_from_meta():
    html = ARTICLE_HTML.replace(
        '<meta property="og:image" content="/images/useful-ai.jpg" />',
        '<meta property="og:image" content="/images/useful-ai.jpg" />'
        '<meta property="article:published_time" content="2026-05-20T08:00:00Z" />',
    )
    extracted = articles.extract_article(html, "https://example.com/final-article")
    assert extracted.published_at == "2026-05-20T08:00:00Z"


def test_extract_article_harvests_published_date_from_jsonld():
    html = ARTICLE_HTML.replace(
        "</head>",
        '<script type="application/ld+json">'
        '{"@type":"NewsArticle","datePublished":"2026-04-01T10:00:00+00:00"}'
        "</script></head>",
    )
    extracted = articles.extract_article(html, "https://example.com/final-article")
    assert extracted.published_at == "2026-04-01T10:00:00+00:00"


def test_extract_article_harvests_published_date_from_byline_element():
    html = ARTICLE_HTML.replace(
        "<h1>Useful AI Article</h1>",
        '<span class="entry-date updated">May 04, 2026</span><h1>Useful AI Article</h1>',
    )
    extracted = articles.extract_article(html, "https://example.com/final-article")
    assert extracted.published_at == "2026-05-04"


def test_extract_article_harvests_published_date_from_visible_header_text():
    html = ARTICLE_HTML.replace(
        "<h1>Useful AI Article</h1>",
        "<h1>Useful AI Article</h1><div>2026-01-29 · 22 mins · Written by Jason Huang</div>",
    )
    extracted = articles.extract_article(html, "https://example.com/final-article")
    assert extracted.published_at == "2026-01-29"


def test_extract_article_handles_js_date_string_meta():
    html = ARTICLE_HTML.replace(
        "</head>",
        '<meta property="pagefind:date" '
        'content="Thu Mar 12 2026 00:00:00 GMT+0000 (Coordinated Universal Time)" /></head>',
    )
    extracted = articles.extract_article(html, "https://example.com/final-article")
    assert "Mar 12 2026" in (extracted.published_at or "")


def test_normalize_date_text_formats():
    assert articles._normalize_date_text("April 23, 2026") == "2026-04-23"
    assert articles._normalize_date_text("30 April 2026") == "2026-04-30"
    assert articles._normalize_date_text("2026/04/20") == "2026-04-20"
    assert articles._normalize_date_text("Published 2026-01-27 by staff") == "2026-01-27"
    assert articles._normalize_date_text("no date here") is None
    assert articles._normalize_date_text("2026/01/50") is None  # invalid day rejected


def test_extract_article_published_date_absent_when_undated():
    extracted = articles.extract_article(ARTICLE_HTML, "https://example.com/final-article")
    assert extracted.published_at is None


def test_fetch_articles_backfills_published_at_from_page(monkeypatch):
    class DatedResponse(FakeResponse):
        text = ARTICLE_HTML.replace(
            "</head>",
            '<meta property="article:published_time" content="2026-05-20T08:00:00Z" /></head>',
        )

    async def fake_router_scrape(_url):
        return router_result_for(DatedResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="web search hit",
        original_url="https://example.com/article",
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert results[0].payload.published_at == "2026-05-20T08:00:00Z"


def test_fetch_articles_prefers_page_published_date_over_provider_date(monkeypatch):
    class DatedResponse(FakeResponse):
        text = ARTICLE_HTML.replace(
            "<h1>Useful AI Article</h1>",
            "<h1>Useful AI Article</h1><div>2026-01-29 · 22 mins · Written by Jason Huang</div>",
        )

    async def fake_router_scrape(_url):
        return router_result_for(DatedResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="web search hit",
        original_url="https://example.com/article",
        published_at="2026-05-29",
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert results[0].payload.published_at == "2026-01-29"


def test_fetch_cache_reuses_body_and_force_refresh_bypasses(monkeypatch, tmp_path):
    monkeypatch.setattr(articles, "_fetch_cache_dir", lambda: tmp_path)
    calls = {"n": 0}

    async def fake_router_scrape(_url):
        calls["n"] += 1
        return router_result_for(FakeResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="web hit",
        original_url="https://example.com/cache-me",
        metadata={"link_quality_score": 0.9},
    )

    async def run():
        sem = asyncio.Semaphore(2)
        miss = await articles._fetch_one(sem, payload, cache_ttl=3600, force_refresh=False)
        hit = await articles._fetch_one(sem, payload, cache_ttl=3600, force_refresh=False)
        forced = await articles._fetch_one(sem, payload, cache_ttl=3600, force_refresh=True)
        return miss, hit, forced

    miss, hit, forced = asyncio.run(run())
    assert calls["n"] == 2  # miss fetched, hit served from cache, forced re-fetched
    assert miss.status == hit.status == "fetched"
    assert hit.title == miss.title  # re-extracted from cached HTML, identical content


def test_fetch_cache_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(articles, "_fetch_cache_dir", lambda: tmp_path)
    calls = {"n": 0}

    async def fake_router_scrape(_url):
        calls["n"] += 1
        return router_result_for(FakeResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="web hit",
        original_url="https://example.com/no-cache",
        metadata={"link_quality_score": 0.9},
    )

    async def run():
        sem = asyncio.Semaphore(2)
        await articles._fetch_one(sem, payload, cache_ttl=0)
        await articles._fetch_one(sem, payload, cache_ttl=0)

    asyncio.run(run())
    assert calls["n"] == 2  # ttl=0 => every call hits the network


def test_fetch_articles_resolves_and_extracts(monkeypatch):
    async def fake_router_scrape(_url):
        return router_result_for(FakeResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://newsletter.example.com/redirect",
        metadata={"link_text": "Useful AI Article"},
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    assert results[0].status == "fetched"
    # The router resolves redirects server-side; the client sees the requested
    # URL as final (no follow-redirect hop on this side anymore).
    assert results[0].final_url == "https://newsletter.example.com/redirect"
    assert results[0].canonical_url == "https://newsletter.example.com/redirect"
    assert results[0].domain == "newsletter.example.com"
    # Relative image paths resolve against the requested URL (no client-side
    # redirect hop to learn the final origin).
    assert results[0].metadata["image_url"] == "https://newsletter.example.com/images/useful-ai.jpg"
    assert results[0].metadata["image_source"] == "og:image"


def test_select_article_payloads_filters_junk_and_deduplicates():
    payloads = [
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://example.com/articles/useful-ai?utm_source=newsletter&_bhlid=abc",
            metadata={"link_text": "Useful AI article"},
        ),
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://example.com/articles/useful-ai?utm_campaign=dupe",
            metadata={"link_text": "Useful AI article"},
        ),
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://example.com/unsubscribe",
            metadata={"link_text": "Unsubscribe"},
        ),
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://x.com/example/status/1",
            metadata={"link_text": "Share on X"},
        ),
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://jobs.ashbyhq.com/openai/example",
            metadata={"link_text": "Researcher, Models"},
        ),
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://link.mail.beehiiv.com/ss/c/u001.example",
            metadata={"link_text": "Trending AI Tools"},
        ),
        NormalizedPayload(
            source_type="gmail_link",
            original_url="https://link.mail.beehiiv.com/ss/c/u002.example",
            metadata={"link_text": "Community AI workflows"},
        ),
    ]

    selected = articles.select_article_payloads(payloads)

    assert len(selected) == 1
    assert selected[0].original_url == "https://example.com/articles/useful-ai"
    assert selected[0].metadata["canonical_url"] == "https://example.com/articles/useful-ai"


def test_fetch_articles_classifies_blocked_and_keeps_newsletter_context(monkeypatch):
    async def fake_router_scrape(_url):
        raise articles.RouterScrapeError("web scrape router returned HTTP 502")

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/paywalled",
        raw_text="Newsletter context says this paywalled story covers agentic AI product workflows.",
        metadata={"link_text": "Paywalled agent story", "parent_subject": "Agentic AI updates"},
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert results[0].status == "fetch_error"
    assert "502" in (results[0].error or "")
    assert "paywalled story covers agentic AI" in results[0].excerpt


def test_fetch_articles_uses_newsletter_context_for_short_pages(monkeypatch):
    async def fake_router_scrape(_url):
        return router_result_for(ShortResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/short",
        raw_text="Newsletter context explains that this link is about local model benchmarks and faster agent workflows.",
        metadata={"link_text": "Short AI item", "parent_subject": "Local model benchmarks"},
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert results[0].status == "no_content"
    assert "local model benchmarks" in results[0].excerpt
    assert "short" in results[0].error


def test_fetch_articles_promotes_short_pages_with_substantial_newsletter_context(monkeypatch):
    async def fake_router_scrape(_url):
        return router_result_for(ShortResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)
    payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/short",
        raw_text=(
            "Google launches managed agents with Linux environments for developers building AI workflows. "
            "The newsletter explains that teams can deploy an agent with one API call, skip sandbox setup, "
            "and move from mobile prototyping to production infrastructure faster."
        ),
        metadata={"link_text": "Google managed agents", "parent_subject": "Agent infrastructure"},
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert results[0].status == "fetched"
    assert results[0].enrichment_source == "newsletter_context"
    assert "managed agents with Linux environments" in results[0].excerpt


def test_select_article_payloads_unwraps_redirect_links():
    payloads = [
        NormalizedPayload(
            source_type="gmail_link",
            original_url=(
                "https://newsletter.example.com/redirect?"
                "url=https%3A%2F%2Fexample.com%2Farticles%2Fuseful-ai%3Futm_source%3Dmail"
            ),
            metadata={"link_text": "Useful AI article"},
        )
    ]

    selected = articles.select_article_payloads(payloads)

    assert selected[0].original_url == "https://example.com/articles/useful-ai"


def test_score_link_candidate_newsletter_redirect():
    # A standard tracking link that would normally get scored very poorly (e.g. 0.12 or less)
    # should get scored at least 0.55 if it's on a known redirect / tracking domain.
    score_normal = articles.score_link_candidate("https://clicks.substack.com/f/a/some-tracking-hash", "generic text")
    assert score_normal >= 0.55

    score_custom = articles.score_link_candidate("https://link.mail.beehiiv.com/ss/c/another-hash", "another generic text")
    assert score_custom >= 0.55


@pytest.mark.parametrize(
    ("source_type", "section", "content_type", "default_score"),
    [
        ("gmail", "Newsletter Content", "newsletter", 0.80),
        ("reddit_thread", "Legacy Discussion", "reddit_thread", 0.65),
        ("reddit_post", "Legacy Discussion", "reddit_thread", 0.65),
        ("podcast_episode", "Podcast Signals", "podcast", 0.65),
        ("youtube_video", "YouTube Videos", "video", 0.65),
        ("collection_chunk", "Collections", "collection", 0.65),
        ("market_snapshot", "Markets", "market", 0.65),
        ("sec_filing", "SEC Filings", "sec_filing", 0.85),
        ("fred_series", "Macro Indicators", "fred_series", 0.88),
    ],
)
def test_direct_article_results_source_table(source_type, section, content_type, default_score):
    payload = NormalizedPayload(
        source_type=source_type,
        source_name="direct source",
        original_url="https://example.com/direct-item",
        raw_text="Direct payload body text for table-driven mapping checks.",
    )

    results = articles.direct_article_results([payload])

    assert len(results) == 1
    result = results[0]
    assert result.status == "fetched"
    assert result.section == section
    assert result.content_type == content_type
    assert result.link_score == pytest.approx(default_score)


def test_direct_article_results_table_covers_every_mapped_source_type():
    table_types = set(articles._DIRECT_SOURCE_META)
    assert table_types == {
        "gmail",
        "reddit_thread",
        "reddit_post",
        "podcast_episode",
        "youtube_video",
        "collection_chunk",
        "market_snapshot",
        "sec_filing",
        "fred_series",
    }


def test_direct_article_results_prefers_quality_score_metadata():
    payload = NormalizedPayload(
        source_type="podcast_episode",
        source_name="podcast feed",
        original_url="https://example.com/episode",
        raw_text="Episode summary text.",
        metadata={"episode_quality_score": 0.91},
    )

    results = articles.direct_article_results([payload])

    assert results[0].link_score == pytest.approx(0.91)


def test_direct_article_results_quality_chain_accepts_any_known_key():
    # Behavior preserved from the pre-table implementation: the score chain tries
    # every known quality key regardless of source_type.
    payload = NormalizedPayload(
        source_type="gmail",
        source_name="newsletter@example.com",
        original_url="https://example.com/newsletter",
        raw_text="Newsletter body.",
        metadata={"thread_quality_score": 0.42},
    )

    results = articles.direct_article_results([payload])

    assert results[0].link_score == pytest.approx(0.42)


def test_direct_article_results_skips_unmapped_or_urlless_payloads():
    unmapped = NormalizedPayload(
        source_type="gmail_link",
        source_name="newsletter@example.com",
        original_url="https://example.com/article",
        raw_text="Link payload handled by the fetch path instead.",
    )
    urlless = NormalizedPayload(
        source_type="gmail",
        source_name="newsletter@example.com",
        original_url="",
        raw_text="Direct payload without a URL.",
    )

    assert articles.direct_article_results([unmapped, urlless]) == []


def _hacker_news_payload(
    *,
    url: str = "https://example.com/articles/agentic-systems?utm_source=hn",
    title: str = "Agentic <em>systems</em> &amp; evaluation",
    snippet: str = "A practical <em>discussion</em> of agents &amp; evaluation.",
    metadata: dict | None = None,
) -> NormalizedPayload:
    return NormalizedPayload(
        id="hn-story-42",
        source_type="hacker_news_story",
        source_name="Hacker News",
        original_url=url,
        raw_text=snippet,
        metadata={
            "title": title,
            "points": 240,
            "num_comments": 81,
            "hn_object_id": "42",
            "hn_url": "https://news.ycombinator.com/item?id=42",
            "search_provider": "hacker_news_algolia",
            "adaptive_query_attempt_id": "attempt-hn-1",
            "link_quality_score": 0.91,
            **(metadata or {}),
        },
    )


def test_hacker_news_payload_is_selected_for_linked_article_fetch():
    payload = _hacker_news_payload()

    selected = articles.select_article_payloads([payload])

    assert len(selected) == 1
    assert selected[0].id == payload.id
    assert selected[0].source_type == "hacker_news_story"
    assert selected[0].original_url == "https://example.com/articles/agentic-systems"
    assert selected[0].metadata["title"] == "Agentic systems & evaluation"
    assert selected[0].metadata["link_quality_score"] == pytest.approx(0.91)


def test_hacker_news_success_uses_linked_article_and_preserves_provenance(
    monkeypatch,
):
    async def fake_router_scrape(_url):
        return router_result_for(FakeResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)

    results = asyncio.run(
        articles.fetch_articles_for_payloads([_hacker_news_payload()])
    )

    assert len(results) == 1
    result = results[0]
    assert result.status == "fetched"
    assert result.title == "Useful AI Article"
    assert "substantial paragraph about an AI system" in result.text
    assert result.payload.id == "hn-story-42"
    assert result.payload.source_type == "hacker_news_story"
    assert result.metadata["adapter"] == "hacker_news"
    assert result.metadata["hacker_news_ingestion"] == "linked_article"
    assert result.metadata["points"] == 240
    assert result.metadata["hn_object_id"] == "42"
    assert result.metadata["adaptive_query_attempt_id"] == "attempt-hn-1"


def test_hacker_news_fetch_failure_uses_sanitized_metadata_without_error_leakage(
    monkeypatch,
):
    async def failing_router_scrape(_url):
        raise RuntimeError("authorization Bearer sk-secret-should-not-leak")

    monkeypatch.setattr(articles, "router_scrape", failing_router_scrape)
    payload = _hacker_news_payload(
        metadata={
            "response_body": "sk-secret-upstream-body",
            "authorization": "Bearer sk-secret-upstream-header",
        }
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    result = results[0]
    assert result.status == "fetched"
    assert result.error is None
    assert result.enrichment_source == "hacker_news_metadata"
    assert result.metadata["hacker_news_ingestion"] == "metadata_fallback"
    assert result.metadata["external_fetch_failure_category"] == "fetch_error"
    assert result.title == "Agentic systems & evaluation"
    assert "<em>" not in result.text
    assert "&amp;" not in result.text
    assert "sk-secret" not in repr(result)
    assert "authorization" not in result.metadata
    assert result.original_url == "https://example.com/articles/agentic-systems"


@pytest.mark.parametrize(
    "status",
    [
        "blocked",
        "fetch_error",
        "http_error",
        "no_content",
        "non_html",
        "not_found",
        "rate_limited",
        "site_error",
    ],
)
def test_hacker_news_failure_categories_are_bounded(status):
    payload = _hacker_news_payload()
    result = articles.ArticleFetchResult(
        payload=payload,
        original_url=str(payload.original_url),
        final_url=None,
        title="",
        text="",
        excerpt="",
        domain="example.com",
        status=status,
        error="sensitive raw failure",
    )

    assert articles._hacker_news_failure_category(result) == status


def test_hacker_news_short_nonempty_linked_content_wins(monkeypatch):
    async def fake_router_scrape(_url):
        return router_result_for(ShortResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)

    results = asyncio.run(
        articles.fetch_articles_for_payloads([_hacker_news_payload()])
    )

    assert len(results) == 1
    assert results[0].status == "fetched"
    assert results[0].metadata["hacker_news_ingestion"] == "linked_article"
    assert results[0].title == "Short AI item"
    assert "Too short to be considered" in results[0].text


def test_hacker_news_title_only_page_uses_metadata_fallback(monkeypatch):
    class TitleOnlyResponse(FakeResponse):
        text = (
            "<html><body><article><h1>"
            "A deliberately long title with no article body beneath it"
            "</h1></article></body></html>"
        )

    async def fake_router_scrape(_url):
        return router_result_for(TitleOnlyResponse())

    monkeypatch.setattr(articles, "router_scrape", fake_router_scrape)

    results = asyncio.run(
        articles.fetch_articles_for_payloads([_hacker_news_payload()])
    )

    assert len(results) == 1
    assert results[0].metadata["hacker_news_ingestion"] == "metadata_fallback"
    assert results[0].title == "Agentic systems & evaluation"


def test_hacker_news_empty_metadata_does_not_manufacture_fallback(monkeypatch):
    async def failing_router_scrape(_url):
        raise RuntimeError("sensitive transport failure")

    monkeypatch.setattr(articles, "router_scrape", failing_router_scrape)
    payload = _hacker_news_payload(title="", snippet="")

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    assert not results[0].fetched
    assert results[0].metadata["hacker_news_ingestion"] == "unusable_failure"
    assert results[0].error is None
    assert "sensitive transport failure" not in repr(results[0])


def test_hacker_news_self_post_uses_metadata_without_network(monkeypatch):
    async def no_network_scrape(_url):
        raise AssertionError("self-post must not enter the router scrape path")

    monkeypatch.setattr(articles, "router_scrape", no_network_scrape)
    payload = _hacker_news_payload(
        url="https://news.ycombinator.com/item?id=42",
    )

    results = asyncio.run(articles.fetch_articles_for_payloads([payload]))

    assert len(results) == 1
    assert results[0].status == "fetched"
    assert results[0].enrichment_source == "hacker_news_metadata"
    assert results[0].metadata["external_fetch_failure_category"] == "self_post"


def test_hacker_news_budget_unselected_external_story_does_not_bypass_cap(
    monkeypatch,
):
    async def no_network_scrape(_url):
        raise AssertionError("zero fetch budget must not open a router scrape")

    monkeypatch.setattr(articles, "router_scrape", no_network_scrape)

    results = asyncio.run(
        articles.fetch_articles_for_payloads(
            [_hacker_news_payload()],
            max_articles=0,
        )
    )

    assert results == []


@pytest.mark.parametrize("reverse", [False, True])
def test_hacker_news_dedupe_prefers_full_fetch_across_adapters_and_aliases(
    reverse,
):
    hn_payload = _hacker_news_payload()
    fallback = articles._hacker_news_fallback_result(
        hn_payload,
        failure_category="blocked",
    )
    assert fallback is not None
    full_payload = NormalizedPayload(
        source_type="gmail_link",
        source_name="web",
        original_url="https://example.com/articles/agentic-systems",
    )
    full = articles.ArticleFetchResult(
        payload=full_payload,
        original_url="https://tracking.example/redirect",
        final_url="https://example.com/articles/agentic-systems?utm_campaign=mail",
        canonical_url="https://example.com/articles/agentic-systems",
        title="Full linked article",
        text="Full article body",
        excerpt="Full article body",
        domain="example.com",
        status="fetched",
    )
    inputs = [fallback, full]
    if reverse:
        inputs.reverse()

    results = articles._dedupe_article_results(inputs)

    assert len(results) == 1
    assert results[0].title == "Full linked article"


def test_hacker_news_failed_fetch_dedupes_against_canonical_url(
    monkeypatch,
):
    async def failing_router_scrape(_url):
        raise articles.RouterScrapeError("web scrape router returned HTTP 502")

    monkeypatch.setattr(articles, "router_scrape", failing_router_scrape)
    hacker_news = _hacker_news_payload(
        url="https://publisher.example/articles/final-story?utm_source=hn",
    )
    direct = NormalizedPayload(
        source_type="gmail",
        source_name="Newsletter",
        original_url="https://publisher.example/articles/final-story",
        raw_text="The newsletter contains a complete summary of the final story.",
    )

    results = asyncio.run(
        articles.fetch_articles_for_payloads([hacker_news, direct])
    )

    assert len(results) == 1
    assert results[0].payload.source_type == "gmail"
    assert results[0].canonical_url == (
        "https://publisher.example/articles/final-story"
    )


def test_hacker_news_metadata_fallback_counts_for_source_floor():
    from backend.agents.discovery import (
        AdapterStatus,
        Candidate,
        DiscoveryResult,
        TopicProfile,
    )
    from backend.app.services import explore

    payload = _hacker_news_payload()
    fallback = articles._hacker_news_fallback_result(
        payload,
        failure_category="blocked",
    )
    assert fallback is not None
    profile = TopicProfile(
        topic_id="topic",
        statement="agent systems",
        scope="agent systems",
        source_selection={"hacker_news": True},
    )
    discovery = DiscoveryResult(
        profile=profile,
        candidates=(Candidate(adapter="hacker_news", payload=payload),),
        statuses=(
            AdapterStatus(
                name="hacker_news",
                status="completed",
                candidate_count=1,
            ),
        ),
    )

    assert explore._result_adapter(fallback) == "hacker_news"
    assert (
        explore._selected_source_starvation(
            discovery,
            {"hacker_news": True},
            [fallback],
        )
        == []
    )
