"""Map app identifiers (Android packages, iOS bundle ids, desktop app names) to categories."""

from __future__ import annotations

CATEGORIES = [
    "social", "video", "games", "news", "communication", "productivity", "browser", "other",
]
# Categories treated as "distracting" when deciding whether a window was low-focus.
DISTRACTING = frozenset({"social", "video", "games", "news"})

_EXACT: dict[str, str] = {
    # Android packages
    "com.instagram.android": "social",
    "com.zhiliaoapp.musically": "social",
    "com.twitter.android": "social",
    "com.reddit.frontpage": "social",
    "com.facebook.katana": "social",
    "com.snapchat.android": "social",
    "com.google.android.youtube": "video",
    "com.netflix.mediaclient": "video",
    "tv.twitch.android.app": "video",
    "com.whatsapp": "communication",
    "org.telegram.messenger": "communication",
    "com.google.android.gm": "communication",
    "com.Slack": "communication",
    "com.microsoft.teams": "communication",
    "com.google.android.apps.messaging": "communication",
    "com.android.chrome": "browser",
    "org.mozilla.firefox": "browser",
    "com.google.android.apps.docs": "productivity",
    "com.notion.id": "productivity",
    "com.todoist": "productivity",
    "com.google.android.calendar": "productivity",
    "com.duolingo": "productivity",
    "com.supercell.clashroyale": "games",
    "com.king.candycrushsaga": "games",
    "com.google.android.apps.magazines": "news",
    "flipboard.app": "news",
    # iOS bundle ids
    "com.burbn.instagram": "social",
    "com.atebits.Tweetie2": "social",
    "com.zhiliaoapp.musically.ios": "social",
    "com.google.ios.youtube": "video",
    "com.netflix.Netflix": "video",
    "net.whatsapp.WhatsApp": "communication",
    "com.apple.MobileSMS": "communication",
    "com.apple.mobilemail": "communication",
    "com.tinyspeck.chatlyio": "communication",
    "com.apple.mobilesafari": "browser",
    "com.apple.mobilenotes": "productivity",
    "com.apple.news": "news",
    # Desktop (ActivityWatch window watcher reports the process / app name)
    "code": "productivity",
    "code.exe": "productivity",
    "pycharm": "productivity",
    "terminal": "productivity",
    "iterm2": "productivity",
    "obsidian": "productivity",
    "notion": "productivity",
    "slack": "communication",
    "discord": "communication",
    "zoom": "communication",
    "mail": "communication",
    "outlook": "communication",
    "google-chrome": "browser",
    "chrome.exe": "browser",
    "firefox": "browser",
    "safari": "browser",
    "steam": "games",
    "spotify": "other",
}

_KEYWORDS: list[tuple[str, str]] = [
    ("instagram", "social"), ("tiktok", "social"), ("twitter", "social"), ("reddit", "social"),
    ("facebook", "social"), ("snapchat", "social"), ("youtube", "video"), ("netflix", "video"),
    ("twitch", "video"), ("prime", "video"), ("game", "games"), ("news", "news"),
    ("whatsapp", "communication"), ("telegram", "communication"), ("slack", "communication"),
    ("mail", "communication"), ("messag", "communication"), ("teams", "communication"),
    ("chrome", "browser"), ("firefox", "browser"), ("browser", "browser"),
    ("docs", "productivity"), ("notion", "productivity"), ("calendar", "productivity"),
    ("code", "productivity"), ("office", "productivity"), ("excel", "productivity"),
    ("word", "productivity"),
]


def categorize(app: str) -> str:
    """Best-effort category for an app id. Exact matches first, then keyword rules."""
    if not isinstance(app, str) or not app:
        return "other"
    if app in _EXACT:
        return _EXACT[app]
    lower = app.lower()
    if lower in _EXACT:
        return _EXACT[lower]
    for kw, cat in _KEYWORDS:
        if kw in lower:
            return cat
    return "other"
