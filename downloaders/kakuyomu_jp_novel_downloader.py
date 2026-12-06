import requests
import time
import re
import json
import sys
from bs4 import BeautifulSoup

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*,q=0.8',
    'Accept-Language': 'ja,en-US;q=0.7,en;q=0.3'
}

work_id = '16817330658105992517'
work_url = f'https://kakuyomu.jp/works/{work_id}'

print('Fetching work page...')
resp = requests.get(work_url, headers=HEADERS, timeout=30)
soup = BeautifulSoup(resp.text, 'html.parser')

# Extract work info
title_el = (soup.select_one('#worksEpisodesEpisodeHeader-workTitle h1 a span[itemprop=name]')
            or soup.select_one('.workTitle')
            or soup.find('meta', property='og:title'))
if title_el and title_el.get('content'):
    work_title = title_el['content'].split(' - ')[0].strip()
elif title_el:
    work_title = title_el.get_text(strip=True)
else:
    work_title = 'Unknown'

author_el = soup.select_one('#contentMain-header-author') or soup.select_one('.authorLink')
author = author_el.get_text(strip=True) if author_el else 'Unknown'

print(f'Work: {work_title}')
print(f'Author: {author}')

# Extract __APOLLO_STATE__ from the HTML
match = re.search(r'"__APOLLO_STATE__":(\{.*)', resp.text)
if not match:
    print('ERROR: Could not find __APOLLO_STATE__ in page')
    sys.exit(1)

text = match.group(1)
depth = 0
end = 0
for j, c in enumerate(text):
    if c == '{':
        depth += 1
    elif c == '}':
        depth -= 1
        if depth == 0:
            end = j + 1
            break

if end == 0:
    print('ERROR: Could not parse Apollo state JSON')
    sys.exit(1)

apollo = json.loads(text[:end])

# Get work from apollo state
work_ref = None
for k, v in apollo.get('ROOT_QUERY', {}).items():
    if isinstance(v, dict) and v.get('__ref', '').startswith('Work:'):
        work_ref = v['__ref']
        break

if not work_ref:
    print('ERROR: Could not find Work in Apollo state')
    sys.exit(1)

work_data = apollo.get(work_ref, {})
toc_v2 = work_data.get('tableOfContentsV2', [])

# Build ordered chapter list
chapters = []
for ref in toc_v2:
    toc_key = ref['__ref']
    toc_data = apollo.get(toc_key, {})
    ch_id = toc_key.split(':')[1]
    ch_key = 'Chapter:' + ch_id
    ch_data = apollo.get(ch_key, {})
    ch_title = ch_data.get('title', 'Unknown Chapter')

    episode_unions = toc_data.get('episodeUnions', [])
    episodes = []
    for ep_ref in episode_unions:
        ep_key = ep_ref['__ref']
        ep_data = apollo.get(ep_key, {})
        episodes.append({
            'id': ep_data.get('id', ''),
            'title': ep_data.get('title', 'Unknown'),
        })

    chapters.append({
        'title': ch_title,
        'episodes': episodes,
    })

total_episodes = sum(len(ch['episodes']) for ch in chapters)
print(f'Total chapters: {len(chapters)}')
print(f'Total episodes: {total_episodes}')

# Download each episode
all_data = []
ep_counter = 0
for ch in chapters:
    ch_downloaded = {'title': ch['title'], 'episodes': []}
    for ep in ch['episodes']:
        ep_counter += 1
        ep_url = f'https://kakuyomu.jp/works/{work_id}/episodes/{ep["id"]}'
        print(f'[{ep_counter}/{total_episodes}] {ep["title"]}')
        page_resp = requests.get(ep_url, headers=HEADERS, timeout=30)
        page_soup = BeautifulSoup(page_resp.text, 'html.parser')

        title_el2 = page_soup.select_one('.episodeTitle')
        title = title_el2.get_text(strip=True) if title_el2 else ep['title']

        content_div = page_soup.select_one('.dd-content') or page_soup.select_one('.widget-episodeBody')
        paragraphs = [p.get_text(strip=True) for p in (content_div.find_all('p') if content_div else [])]

        ch_downloaded['episodes'].append({'title': title, 'paragraphs': paragraphs})
        time.sleep(1)
    all_data.append(ch_downloaded)

# Save to file
print('Saving...')
with open('novel_output.txt', 'w', encoding='utf-8') as f:
    f.write('=' * 70 + '\n')
    f.write(f'作品名: {work_title}\n')
    f.write(f'作者: {author}\n')
    f.write(f'エピソード数: {total_episodes}\n')
    f.write('=' * 70 + '\n\n')

    ep_counter = 0
    for ch_data in all_data:
        f.write('\n' + '#' * 70 + '\n')
        f.write(f'   {ch_data["title"]}\n')
        f.write('#' * 70 + '\n\n')
        for ep_data in ch_data['episodes']:
            ep_counter += 1
            f.write('\n' + '=' * 50 + '\n')
            f.write(f'第{ep_counter}話: {ep_data["title"]}\n')
            f.write('=' * 50 + '\n\n')
            for para in ep_data['paragraphs']:
                f.write(para + '\n\n')

    f.write('\n' + '=' * 70 + '\n')
    f.write('--- End of novel ---\n')
    f.write('=' * 70 + '\n')

print(f'Done! Saved to novel_output.txt ({total_episodes} episodes)')
