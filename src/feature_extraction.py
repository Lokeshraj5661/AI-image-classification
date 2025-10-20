from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import re
import tldextract


@dataclass
class URLFeatures:
    has_ip: int
    num_dots: int
    url_length: int
    has_at: int
    has_hyphen: int
    num_subdirs: int
    tld_length: int


_ip_pattern = re.compile(r'^(?:\d{1,3}\.){3}\d{1,3}$')


def extract_features(url: str) -> Dict[str, int]:
    parts = tldextract.extract(url)
    domain = '.'.join(p for p in [parts.subdomain, parts.domain, parts.suffix] if p)
    path_part = url.split('/', 3)[3] if url.count('/') >= 3 else ''

    has_ip = 1 if _ip_pattern.match(parts.domain or '') else 0
    num_dots = domain.count('.')
    url_length = len(url)
    has_at = 1 if '@' in url else 0
    has_hyphen = 1 if '-' in domain else 0
    num_subdirs = path_part.count('/')
    tld_length = len(parts.suffix or '')

    return {
        'has_ip': has_ip,
        'num_dots': num_dots,
        'url_length': url_length,
        'has_at': has_at,
        'has_hyphen': has_hyphen,
        'num_subdirs': num_subdirs,
        'tld_length': tld_length,
    }


def batch_extract(urls: List[str]) -> List[Dict[str, int]]:
    return [extract_features(u) for u in urls]


