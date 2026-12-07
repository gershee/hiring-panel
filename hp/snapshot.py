"""Snapshot the three input sources (resume, website, LinkedIn) and the job descriptions as plain text.

Everything the judges see is written to inputs/<date>/ so a run is reproducible even after the live
sources change. Phone numbers are masked in snapshots (the signal 'a phone number is present' is kept).
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import socket
import sys
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urljoin, urlparse

import requests

from .config import INPUTS_DIR, JDS_DIR
from .judge import strip_invisible

UA = "Mozilla/5.0 (compatible; HiringPanelSnapshot/0.1)"
PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\d)")
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 10
_HIDDEN_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden|"
    r"opacity\s*:\s*0(?:\.0+)?|font-size\s*:\s*0(?:[a-z%]+)?)\s*(?:!important\s*)?(?:;|$)",
    re.I,
)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mask_phone(text: str) -> str:
    return PHONE_RE.sub("[phone number]", text)


# --- resume ---------------------------------------------------------------
def extract_pdf_text(path: Path) -> str:
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            pages = [p.get_text("text") for p in doc]
    except ImportError:
        from pypdf import PdfReader

        pages = [p.extract_text() or "" for p in PdfReader(str(path)).pages]
    text = "\n\n".join(pages)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- website --------------------------------------------------------------
class _TextExtractor(HTMLParser):
    BLOCK = {"p", "div", "section", "article", "header", "footer", "nav", "li", "ul", "ol", "br", "h1", "h2",
             "h3", "h4", "h5", "h6", "tr", "main", "figure", "figcaption", "blockquote", "details", "summary"}
    SKIP = {"script", "style", "noscript", "svg", "template", "head"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.out: list[str] = []
        self.skip_depth = 0
        self._tag_stack: list[tuple[str, bool]] = []
        self.href_stack: list[str | None] = []
        self.title = ""
        self._in_title = False
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): v for k, v in attrs}
        hidden = "hidden" in a or bool(_HIDDEN_STYLE_RE.search(a.get("style") or ""))
        if tag == "title":
            self._in_title = True
        skip_this = (tag in self.SKIP and tag != "head") or hidden
        if tag not in self.VOID:
            if skip_this:
                self.skip_depth += 1
            self._tag_stack.append((tag, skip_this))
        if self.skip_depth or hidden:
            if tag == "a":
                self.href_stack.append(None)
            return
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag == "a":
            href = a.get("href")
            if not href or href.startswith("#") or "/cdn-cgi/l/email-protection" in href:
                # in-page anchors and Cloudflare-obfuscated emails: no useful URL to show or crawl
                self.href_stack.append(None)
            else:
                self.href_stack.append(urljoin(self.base, href))
                self.links.append(urljoin(self.base, href))
        if tag == "img" and a.get("alt"):
            self.out.append(f" [image: {a['alt']}] ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        was_skipping = self.skip_depth > 0
        if tag not in self.VOID:
            for idx in range(len(self._tag_stack) - 1, -1, -1):
                if self._tag_stack[idx][0] == tag:
                    for _, added_skip in self._tag_stack[idx:]:
                        if added_skip and self.skip_depth:
                            self.skip_depth -= 1
                    del self._tag_stack[idx:]
                    break
        if was_skipping:
            if tag == "a" and self.href_stack:
                self.href_stack.pop()
            return
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag == "a" and self.href_stack:
            href = self.href_stack.pop()
            if href and urlparse(href).scheme in ("http", "https"):
                self.out.append(f" [link: {href}]")
            elif href and href.startswith("mailto:"):
                self.out.append(f" [{href}]")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if not self.skip_depth and not self._in_title:
            self.out.append(data)

    def text(self) -> str:
        raw = strip_invisible("".join(self.out))
        lines = [re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in raw.splitlines()]
        txt = "\n".join(ln for ln in lines if ln)
        title = strip_invisible(self.title).strip()
        return (f"[page title: {title}]\n" if title else "") + txt


def decode_cf_emails(html: str) -> str:
    """Cloudflare obfuscates emails for non-JS clients; a real visitor's browser decodes them. Do the same."""
    def dec(m):
        h = m.group(1)
        key = int(h[:2], 16)
        return "".join(chr(int(h[i:i + 2], 16) ^ key) for i in range(2, len(h), 2))

    html = re.sub(r'<span class="__cf_email__"[^>]*data-cfemail="([0-9a-f]+)"[^>]*>.*?</span>', dec, html, flags=re.S)
    return re.sub(r'href="/cdn-cgi/l/email-protection#([0-9a-f]+)"', lambda m: f'href="mailto:{dec(m)}"', html)


def html_to_text(html: str, base_url: str) -> tuple[str, list[str]]:
    p = _TextExtractor(base_url)
    p.feed(decode_cf_emails(html))
    return p.text(), p.links


def _normalize_host(url: str) -> str:
    return (urlparse(url).hostname or "").rstrip(".").lower()


def _same_site(url: str, base_host: str) -> bool:
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return False
    host = (p.hostname or "").rstrip(".").lower()
    base = base_host.rstrip(".").lower()
    if not host or not base:
        return False
    if host == base:
        return True
    try:
        ipaddress.ip_address(base)
        return False
    except ValueError:
        return host.endswith("." + base)


def _is_public_ip(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%")[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _check_public_host(host: str) -> None:
    if not host:
        raise ValueError("empty host")
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError(f"could not resolve host {host!r}: {e}") from e
    if not infos:
        raise ValueError(f"no addresses resolved for {host!r}")
    for info in infos:
        addr = info[4][0]
        if not _is_public_ip(addr):
            raise ValueError(f"refused non-public address {addr} for host {host!r}")


def _hdr(headers: dict, name: str, default: str = "") -> str:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return default


def _safe_get(url: str, base_host: str, *, timeout: int = 20, max_bytes: int = MAX_RESPONSE_BYTES,
              max_redirects: int = MAX_REDIRECTS) -> SimpleNamespace:
    """Fetch an http(s) URL, validating host and public IP on every redirect hop and capping response size."""
    current = url
    for _ in range(max_redirects + 1):
        if not _same_site(current, base_host):
            raise ValueError(f"refused cross-site URL: {current}")
        _check_public_host(_normalize_host(current))
        r = requests.get(current, headers={"User-Agent": UA}, timeout=timeout, allow_redirects=False, stream=True)
        try:
            loc = _hdr(r.headers, "location")
            if r.status_code in (301, 302, 303, 307, 308) and loc:
                current = urljoin(current, loc)
                continue
            cl = _hdr(r.headers, "content-length")
            if cl:
                try:
                    if int(cl) > max_bytes:
                        raise ValueError(f"response too large ({cl} > {max_bytes} bytes)")
                except ValueError as e:
                    if "response too large" in str(e):
                        raise
            chunks = []
            total = 0
            for chunk in r.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"response exceeded {max_bytes} bytes")
                chunks.append(chunk)
            encoding = getattr(r, "encoding", None) or "utf-8"
            text = b"".join(chunks).decode(encoding, errors="replace")
            return SimpleNamespace(status_code=r.status_code, headers=r.headers, text=text, url=current)
        finally:
            r.close()
    raise ValueError(f"too many redirects (> {max_redirects})")


def snapshot_website(base_url: str, dist_dir: Path | None, max_linked: int = 6, linked_chars: int = 4000):
    meta: dict = {"url": base_url, "method": "live", "pages": []}
    base_host = _normalize_host(base_url)
    main_html = None
    main_url = base_url
    try:
        r = _safe_get(base_url, base_host, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}")
        main_html = r.text
        main_url = r.url
    except Exception as e:  # fall back to the local build
        meta["live_error"] = repr(e)[:200]
    if main_html is None and dist_dir and (dist_dir / "index.html").exists():
        main_html = (dist_dir / "index.html").read_text(encoding="utf-8")
        meta["method"] = "local dist (live fetch failed)"
    if main_html is None:
        raise RuntimeError("could not obtain website HTML from live site or dist")
    if dist_dir and (dist_dir / "index.html").exists():
        strip = lambda h: re.sub(r"\s*\[[^\]]*\]", "", html_to_text(h, base_url)[0]).strip()  # noqa: E731
        meta["live_text_equals_dist_text"] = strip((dist_dir / "index.html").read_text(encoding="utf-8")) == strip(main_html)

    main_text, links = html_to_text(main_html, main_url)
    parts = [f"=== PAGE: {base_url} (main page) ===\n{main_text}"]
    meta["pages"].append({"url": base_url, "chars": len(main_text)})

    # linked same-site pages (HTML only; skip anchors, assets and documents)
    seen = {base_url.rstrip("/"), main_url.rstrip("/")}
    todo = []
    for link in links:
        u = link.split("#")[0]
        if not u or u.rstrip("/") in seen or not _same_site(u, base_host):
            continue
        if re.search(r"\.(pdf|png|jpe?g|webp|gif|mp4|css|js|ico|svg)(\?|$)", u, re.I):
            meta.setdefault("skipped_assets", []).append(u)
            continue
        seen.add(u.rstrip("/"))
        todo.append(u)
    for u in todo[:max_linked]:
        try:
            rr = _safe_get(u, base_host, timeout=20)
            if rr.status_code != 200 or "html" not in _hdr(rr.headers, "content-type").lower():
                meta["pages"].append({"url": u, "error": f"status {rr.status_code}"})
                continue
            txt, _ = html_to_text(rr.text, rr.url)
            truncated = len(txt) > linked_chars
            parts.append(f"=== PAGE: {u} (linked from main page; first {linked_chars} chars) ===\n{txt[:linked_chars]}")
            meta["pages"].append({"url": u, "chars": len(txt), "truncated": truncated})
        except Exception as e:
            meta["pages"].append({"url": u, "error": repr(e)[:120]})
    return "\n\n".join(parts), meta


# --- linkedin -------------------------------------------------------------
def try_linkedin_live(url: str) -> str | None:
    """Logged-out fetch. LinkedIn almost always answers 999 or an auth wall; return None when blocked."""
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=20)
    except Exception:
        return None
    if r.status_code != 200 or "authwall" in r.url or len(r.text) < 3000:
        return None
    text, _ = html_to_text(r.text, url)
    return text if len(text) > 800 else None


def snapshot_linkedin(url: str, capture_file: Path | None):
    meta = {"url": url, "logged_in": False}
    live = try_linkedin_live(url)
    if live:
        meta.update(method="live logged-out fetch", completeness="public-view")
        return live, meta
    if capture_file and capture_file.exists():
        meta.update(method=f"pre-captured public view ({capture_file.name})", completeness="partial/public-view",
                    live_fetch="blocked (auth wall / non-200)")
        return capture_file.read_text(encoding="utf-8").strip(), meta
    raise RuntimeError("LinkedIn live fetch blocked and no --linkedin-capture file supplied")


# --- job descriptions -----------------------------------------------------
def snapshot_ashby_jd(board: str, job_id: str, out_name: str) -> dict:
    """Fetch a posting via Ashby's public job-board API and store its plain-text description."""
    r = requests.get(f"https://api.ashbyhq.com/posting-api/job-board/{board}", timeout=60)
    r.raise_for_status()
    job = next(j for j in r.json()["jobs"] if job_id in j["jobUrl"])
    text = job["descriptionPlain"]
    # drop benefits/perks boilerplate; it is irrelevant to screening and wastes tokens
    text = re.split(r"\n\s*(?:BENEFITS AVAILABLE TO ALL|FULL-TIME EMPLOYEES AT COHERE ENJOY)", text)[0].strip()
    header = (f"JOB: {job['title']}\nCOMPANY: {board.capitalize()}\nLOCATION: {job.get('location')}"
              f" | workplace: {job.get('workplaceType')} | remote allowed: {job.get('isRemote')}\nURL: {job['jobUrl']}\n\n")
    JDS_DIR.mkdir(exist_ok=True)
    (JDS_DIR / f"{out_name}.txt").write_text(header + text + "\n", encoding="utf-8")
    meta = {"title": job["title"], "company": board.capitalize(), "url": job["jobUrl"], "location": job.get("location"),
            "published": job.get("publishedAt"), "fetched": date.today().isoformat(),
            "sha256": sha256(header + text + "\n")}
    (JDS_DIR / f"{out_name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# --- orchestration --------------------------------------------------------
def snapshot_all(resume_pdf: Path, website_url: str, dist_dir: Path | None, linkedin_url: str,
                 linkedin_capture: Path | None, when: str | None = None) -> Path:
    today = date.today().isoformat()
    when = when or today
    out = INPUTS_DIR / when
    if (out / "meta.json").exists():
        # never overwrite an existing snapshot (baseline runs point at it); take the next free suffix
        n = 2
        while (INPUTS_DIR / f"{when}-{n}" / "meta.json").exists():
            n += 1
        out = INPUTS_DIR / f"{when}-{n}"
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"date": today, "folder": out.name, "sources": {}}

    resume = mask_phone(extract_pdf_text(resume_pdf))
    meta["sources"]["resume"] = {"path": str(resume_pdf).replace(str(Path.home()), "~"), "method": "pymupdf text extraction"}

    site, smeta = snapshot_website(website_url, dist_dir)
    meta["sources"]["website"] = smeta
    li, lmeta = snapshot_linkedin(linkedin_url, linkedin_capture)
    meta["sources"]["linkedin"] = lmeta

    for name, text in (("resume", resume), ("website", mask_phone(site)), ("linkedin", mask_phone(li))):
        (out / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
        meta["sources"][name]["chars"] = len(text)
        meta["sources"][name]["sha256"] = sha256(text + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"snapshot written to {out}", file=sys.stderr)
    return out
