"""Bidirectional Tier-3 PII, Local Path, Private IP & Secret Scrubber.

Implements 04_AGENT_ROUTING_AND_DELEGATION_SPEC.md §4.1:
- Masks Windows/Unix user paths, private LAN / Tailscale IPs, emails, and API tokens
  before any packet leaves the host for a Tier-3 (External Cloud) worker.
- Restores safe environmental tokens (<USER_PATH_n>, <PRIVATE_IP_n>, <EMAIL_n>)
  back into worker responses locally, while keeping secrets (<REDACTED_SECRET_n>)
  permanently masked by default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: scrub high-entropy secrets/tokens first, then paths, IPs, emails.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private key blocks (RSA / EC / OPENSSH / generic PRIVATE KEY)
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    ),
    # OpenAI / GitHub / Google / AWS / JWT high-entropy credentials
    re.compile(
        r"\b(?:"
        r"sk-[A-Za-z0-9_\-]{16,}|"
        r"gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|"
        r"AIza[0-9A-Za-z_\-]{25,}|"
        r"(?:AKIA|ASIA)[0-9A-Z]{16}|"
        r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{8,}"
        r")\b"
    ),
    # Bearer tokens & .env / key-value secret assignments
    re.compile(
        r"(?i)\b(?:"
        r"bearer\s+[A-Za-z0-9\-._~+/]+=*|"
        r"[A-Z0-9_]*(?:api[_-]?key|secret[_-]?key|access[_-]?key|private[_-]?key|auth[_-]?token|client[_-]?secret|password|passwd|db_secret|jwt_secret|signing_secret)[A-Z0-9_]*\s*[:=]\s*['\"]?[^\s'\"<>`,;]{6,}['\"]?"
        r")"
    ),
)

# Windows user paths supporting CJK & spaced intermediate folders (e.g. C:\Users\開発者\My Project\secret_cfg.json)
# without swallowing trailing prose words or a following Unix path after the final filename segment.
_WIN_SEG_NO_SPACE = r"[^\\/:\s\"'<>|「」『』()（）\[\]、。,;]+"
_WIN_SEG_NO_DOT = r"[^\\/:\s.\"'<>|「」『』()（）\[\]、。,;]+"
_WIN_USER_PATH_RE = re.compile(
    rf"(?i)\b[A-Z]:\\Users\\"
    rf"(?:{_WIN_SEG_NO_SPACE}(?:[ ]+{_WIN_SEG_NO_SPACE}){{0,3}}(?=\\)|{_WIN_SEG_NO_SPACE})"
    rf"(?:\\{_WIN_SEG_NO_SPACE}(?:[ ]+{_WIN_SEG_NO_SPACE}){{0,3}}(?=\\))*"
    rf"(?:\\(?:{_WIN_SEG_NO_DOT}(?:[ ]+{_WIN_SEG_NO_DOT}){{0,2}}\.[A-Za-z0-9]{{1,8}}|{_WIN_SEG_NO_SPACE}))*"
)
_UNIX_SEG_NO_SPACE = r"[^/\\\s\"'<>|「」『』()（）\[\]、。,;]+"
_UNIX_SEG_NO_DOT = r"[^/\\\s.\"'<>|「」『』()（）\[\]、。,;]+"
_UNIX_USER_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9])/(?:home|Users)/"
    rf"(?:{_UNIX_SEG_NO_SPACE}(?:[ ]+{_UNIX_SEG_NO_SPACE}){{0,3}}(?=/)|{_UNIX_SEG_NO_SPACE})"
    rf"(?:/{_UNIX_SEG_NO_SPACE}(?:[ ]+{_UNIX_SEG_NO_SPACE}){{0,3}}(?=/))*"
    rf"(?:/(?:{_UNIX_SEG_NO_DOT}(?:[ ]+{_UNIX_SEG_NO_DOT}){{0,2}}\.[A-Za-z0-9]{{1,8}}|{_UNIX_SEG_NO_SPACE}))*"
)

# RFC1918 + Loopback + Tailscale CGNAT (100.64.0.0/10)
_PRIVATE_IPV4_RE = re.compile(
    r"\b(?:"
    r"127\.(?:\d{1,3}\.){2}\d{1,3}|"
    r"10\.(?:\d{1,3}\.){2}\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[0-1]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


@dataclass
class ScrubSession:
    """Per-request local mapping table (never serialized into external packets)."""

    forward_map: dict[str, str] = field(default_factory=dict)
    reversible_map: dict[str, str] = field(default_factory=dict)
    redacted_secret_count: int = 0
    counters: dict[str, int] = field(default_factory=dict)

    def _assign_token(self, raw_value: str, prefix: str, reversible: bool) -> str:
        if raw_value in self.forward_map:
            return self.forward_map[raw_value]
        idx = self.counters.get(prefix, 0) + 1
        self.counters[prefix] = idx
        placeholder = f"<{prefix}_{idx}>"
        self.forward_map[raw_value] = placeholder
        if reversible:
            self.reversible_map[placeholder] = raw_value
        else:
            self.redacted_secret_count += 1
        return placeholder

    def restore_safe(self, text: str) -> str:
        """Restore non-secret placeholders (<USER_PATH_n>, <PRIVATE_IP_n>, <EMAIL_n>)."""
        if not text or not self.reversible_map:
            return text
        out = text
        for placeholder, original in self.reversible_map.items():
            out = out.replace(placeholder, original)
        return out


class Tier3PIIScrubber:
    """Host FSM hard guardrail for external cloud delegation packets."""

    def __init__(self, *, path_placeholder_prefix: str = "USER_PATH") -> None:
        self.path_placeholder_prefix = str(path_placeholder_prefix or "USER_PATH")

    def scrub_text(self, text: str, session: ScrubSession | None = None) -> tuple[str, ScrubSession]:
        sess = session if session is not None else ScrubSession()
        if not text:
            return text, sess

        out = text
        for pat in _SECRET_PATTERNS:
            out = pat.sub(lambda m: sess._assign_token(m.group(0), "REDACTED_SECRET", reversible=False), out)

        path_prefix = self.path_placeholder_prefix
        out = _WIN_USER_PATH_RE.sub(lambda m: sess._assign_token(m.group(0), path_prefix, reversible=True), out)
        out = _UNIX_USER_PATH_RE.sub(lambda m: sess._assign_token(m.group(0), path_prefix, reversible=True), out)
        out = _PRIVATE_IPV4_RE.sub(lambda m: sess._assign_token(m.group(0), "PRIVATE_IP", reversible=True), out)
        out = _EMAIL_RE.sub(lambda m: sess._assign_token(m.group(0), "EMAIL", reversible=True), out)
        return out, sess

    def scrub_list(self, items: list[str], session: ScrubSession | None = None) -> tuple[list[str], ScrubSession]:
        sess = session if session is not None else ScrubSession()
        scrubbed = []
        for item in items:
            s_text, sess = self.scrub_text(item, sess)
            scrubbed.append(s_text)
        return scrubbed, sess
