"""Presentation palettes for AgentWeather (no network or storage changes)."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Theme:
    bg: str
    glow: str
    panel: str
    panel2: str
    line: str
    text: str
    muted: str
    accent: str
    accent2: str
    hero1: str
    hero2: str
    hero3: str
    palette: tuple[str, ...]
    light: bool = False

    @property
    def plot_template(self):
        return 'plotly_white' if self.light else 'plotly_dark'

    def css(self):
        """Only trusted, fixed theme definitions are interpolated into CSS."""
        values = {k: getattr(self, k) for k in (
            'bg','glow','panel','panel2','line','text','muted','accent','accent2',
            'hero1','hero2','hero3')}
        assert all(re.fullmatch(r'#[0-9a-fA-F]{6}', value) for value in values.values())
        values.update({'scheme': 'light' if self.light else 'dark',
                       'hero-text': '#ffffff', 'hero-muted': '#e3edf8',
                       'hero-accent': '#e4f6ff'})
        return ':root {' + ''.join(f'--aw-{k}:{v};' for k,v in values.items()) + '}'


THEMES = {
    'Ocean Blue': Theme('#08111f','#142b46','#101d2f','#14243a','#2b4059','#f0f6ff','#a5b6cd','#67d9f2','#90b5ff','#173e62','#17486c','#17304c',('#67d9f2','#a9a3ff','#f5b66d','#6ee7b7','#f58eab','#90b5ff','#e3d87e','#b3d5eb')),
    'Aurora Purple': Theme('#130d25','#36204e','#211631','#2b1d40','#503767','#faf3ff','#c4b2d9','#cfacff','#f4a9df','#49256d','#654090','#35214f',('#cfacff','#f4a9df','#ffc587','#7ee5d0','#a0b6ff','#e7df8c','#f6a6a3','#b0d7f4')),
    'Emerald Forest': Theme('#071914','#12382b','#10271e','#17372b','#315c48','#effcf4','#a9cdb8','#79e5b1','#99e6d6','#18563f','#23674a','#123a2d',('#79e5b1','#c1d988','#80d9f2','#ffca87','#e8b8ff','#f5a6a6','#b7e5d8','#c1cbfa')),
    'Sunset Amber': Theme('#1c110d','#4b2819','#2a1b16','#37251e','#664735','#fff5e8','#e0bfa5','#ffb670','#ffcf87','#743b24','#964b29','#502c20',('#ffb670','#ffcf87','#ff8f9f','#81d6c6','#b2b8ff','#f4e099','#e9b9e6','#a3d9fa')),
    'Midnight Rose': Theme('#1a0d18','#472238','#291724','#362032','#603c52','#fff2f8','#dbb6c9','#ff96bb','#e4a9fd','#6b2947','#873755','#49233b',('#ff96bb','#e4a9fd','#ffc38e','#8edfd1','#a8bcff','#e7e293','#f0b7c9','#b8d9ee')),
    'Arctic Light': Theme('#f0f5fb','#dceaf7','#ffffff','#e8f0f8','#c7d5e3','#152d47','#48627c','#086b9a','#2853a1','#24517e','#286991','#214563',('#086b9a','#7050b4','#a54a16','#08775e','#ad376e','#2853a1','#806509','#475b70'),True),
}
DEFAULT_THEME = 'Ocean Blue'
