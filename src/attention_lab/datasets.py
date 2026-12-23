"""Offline toy corpora and safe archive/network loaders for all demos and tests."""

from __future__ import annotations

import math
import stat
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PureWindowsPath

SCIFI_CORPUS: tuple[str, ...] = (
    "the rocket launch was loud",
    "the alien saw the astronaut",
    "mars is a red planet",
    "the astronaut flew the rocket",
    "the star is far away",
    "captains log stardate 2025 we have entered the nebula",
    "the nebula is filled with purple gas and static energy",
    "sensors are detecting a signal from the unknown planet",
    "shields are holding at fifty percent power captain",
    "engage the warp drive to escape the black hole",
    "the alien ship is hailing us on all frequencies",
    "beam me up scotty the surface is toxic",
    "the droid fixed the hyperdrive engine just in time",
    "red alert all hands to battle stations immediately",
    "we come in peace do not fire your lasers",
    "orbiting the red planet to scan for water",
    "the asteroid field is too dense to navigate safely",
    "oxygen levels are critical in cargo bay four",
    "prepare the shuttle for landing on the moon",
    "galaxy map updated with new wormhole coordinates",
)

FACTOID_CORPUS: tuple[str, ...] = (
    "paris is the capital of france",
    "berlin is the capital of germany",
    "rome is the capital of italy",
    "madrid is the capital of spain",
    "london is the capital of england",
    "the sky is blue during the day",
    "the grass is green in the summer",
    "apples are red and delicious",
    "bananas are yellow and sweet",
    "dogs are loyal pets",
    "cats are independent pets",
    "fire is hot and bright",
    "ice is cold and slippery",
    "water is essential for life",
    "python is a great programming language",
    "transformers use self attention mechanisms",
    "bert is a bidirectional encoder model",
    "gpt is a causal decoder model",
)

TINY_EN_FR_PAIRS: tuple[tuple[str, str], ...] = (
    ("i am happy .", "je suis heureux ."),
    ("i am sad .", "je suis triste ."),
    ("she is my friend .", "elle est mon amie ."),
    ("he is my friend .", "il est mon ami ."),
    ("this is a book .", "ceci est un livre ."),
    ("that is a cat .", "cela est un chat ."),
    ("where are you going ?", "ou vas tu ?"),
    ("thank you very much .", "merci beaucoup ."),
    ("good morning my friend .", "bonjour mon ami ."),
    ("the sky is blue .", "le ciel est bleu ."),
    ("we love music .", "nous aimons la musique ."),
    ("they live in paris .", "ils habitent a paris ."),
)

MINI_SHAKESPEARE_CORPUS: str = """ROMEO:
But soft! what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief.

JULIET:
O Romeo, Romeo! wherefore art thou Romeo?
Deny thy father and refuse thy name;
Or, if thou wilt not, be but sworn my love,
And I'll no longer be a Capulet.

KING:
Now is the winter of our discontent
Made glorious summer by this sun of York;
And all the clouds that lour'd upon our house
In the deep bosom of the ocean buried.

HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles.
"""


def _validate_url(url: str, *, allow_http: bool) -> None:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if not parsed.netloc:
        raise ValueError(f"URL is missing host: {url!r}")
    if scheme != "https" and not (allow_http and scheme == "http"):
        raise ValueError(f"Refusing insecure or unsupported URL scheme: {url!r}")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, *, allow_http: bool) -> None:
        self._allow_http = allow_http

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        _validate_url(newurl, allow_http=self._allow_http)
        return super().redirect_request(req, fp, code, msg, headers, newurl)  # type: ignore[arg-type]


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_total_bytes: int = 256 * 1024 * 1024,
) -> list[Path]:
    """Safely extract a zip archive into ``dest_dir``, preventing Zip Slip and symlink attacks."""
    if max_total_bytes < 1:
        raise ValueError(f"max_total_bytes must be >= 1, got {max_total_bytes}")
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        targets: list[tuple[zipfile.ZipInfo, Path]] = []
        declared_bytes = 0
        for member in members:
            raw_name = member.filename
            win_path = PureWindowsPath(raw_name)
            if (
                win_path.drive
                or win_path.is_absolute()
                or raw_name.startswith(("/", "\\"))
                or any(":" in part for part in win_path.parts)
            ):
                raise ValueError(f"Unsafe zip member path detected: {raw_name!r}")

            file_type = stat.S_IFMT(member.external_attr >> 16)
            if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Unsafe zip member type detected: {raw_name!r}")

            target = (dest_resolved / raw_name).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Unsafe zip member path detected: {raw_name!r}")
            if not member.is_dir() and target == dest_resolved:
                raise ValueError(f"Unsafe zip member path detected: {raw_name!r}")

            if not member.is_dir():
                declared_bytes += member.file_size
                if declared_bytes > max_total_bytes:
                    raise ValueError(
                        f"Archive uncompressed size exceeds limit ({max_total_bytes} bytes)"
                    )
            targets.append((member, target))

        dest_resolved.mkdir(parents=True, exist_ok=True)
        written_bytes = 0
        for member, target in targets:
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        written_bytes += len(chunk)
                        if written_bytes > max_total_bytes:
                            raise ValueError(
                                f"Archive uncompressed size exceeds limit ({max_total_bytes} bytes)"
                            )
                        dst.write(chunk)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            extracted.append(target)
    return extracted


def download_text(
    url: str,
    *,
    timeout: float = 15.0,
    allow_http: bool = False,
    max_bytes: int = 16 * 1024 * 1024,
) -> str:
    """Download UTF-8 text from a validated URL without allowing HTTPS-to-HTTP downgrades."""
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout must be finite and > 0, got {timeout}")
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
    _validate_url(url, allow_http=allow_http)

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "attention-lab/0.2.0 (+https://github.com/arman1o1/attention)"},
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler(allow_http=allow_http))
    with opener.open(req, timeout=timeout) as resp:
        _validate_url(resp.geturl(), allow_http=allow_http)
        raw: bytes = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"Response exceeds size limit ({max_bytes} bytes)")
        return raw.decode("utf-8-sig")
