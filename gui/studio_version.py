import os

# publish-studio.ps1 / studio-release.yml tu tang so nay moi lan phat hanh
STUDIO_VERSION = '1.9.11'
# Bien moi truong chi dung de thu nghiem may chu cap nhat khac
UPDATE_URL = os.environ.get('YTDLP_STUDIO_UPDATE_URL') or 'https://ytdlp.luangroup.asia/latest.json'
FALLBACK_UPDATE_URL = 'https://github.com/luanlengoc1991-art/yt-dlp/releases/latest/download/latest.json'
