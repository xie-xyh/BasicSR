#!/usr/bin/env python3
"""Lightweight, silky-smooth threaded web review tool for MaritimeRealHazy_V4.

Supports three modes:
  - --mode curated1593 : 1,593 unreviewed train_curated clean images (P0/P2/P1/P3)
  - --mode chosen801   : 801 chosen images (val 120 + test 150 + train_chosen 531) for unified re-check
  - --mode lowfade1223 : 1,223 reject/04_low_fade_lt195 images in Rescue Mode (click = rescue into train)

Zero lag & ultra-low RAM (<65 MB server RSS, <150 MB browser RAM):
  - Pre-caches 480px-wide JPEG Q82 thumbnails (~18 KB each) on disk once.
  - Streams thumbnails & full-res originals directly from disk with Cache-Control headers.
  - Paginated grid (default 60/page) with instant optimistic single-click + atomic JSON save.
"""
import argparse
import csv
import json
import mimetypes
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import cv2

cv2.setNumThreads(0)

REPO_ROOT = Path(__file__).resolve().parents[3]
V4_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy_V4'
FINAL_ROOT = REPO_ROOT / 'datasets/MaritimeRealHazy'
MANIFEST_CSV = V4_ROOT / 'manifests/split_manifest_v4.csv'
MANIFEST_4F_CSV = V4_ROOT / 'manifests/v4_final_4folder_manifest.csv'
MANIFEST_FINAL_CSV = FINAL_ROOT / 'manifests/split_manifest.csv'

P2_SOURCES = {
    'shore_livecams', 'mvtd_keyframes', 'marine_obj_insseg',
    'waterscenes_mini', 'ots_sea_clean', 'mcships_lite',
}
P1_SOURCES = {'owh_mixed_clear', 'owh_accv2020_clean'}


def load_items(mode: str):
    items = []
    if mode == 'final1515':
        with open(MANIFEST_FINAL_CSV, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                sp = r['split']
                rel = r['rel_path']
                src = r['source']
                fn = r['filename']
                is_v4c = str(r.get('v4_cropped', '0')).lower() in ('1', 'true')
                is_v3c = str(r.get('v3_cropped', '0')).lower() in ('1', 'true')
                items.append({
                    'id': f'{sp}/{rel}',
                    'disk_rel': f'{sp}/{rel}',
                    'tier': sp,
                    'source': src,
                    'name': fn,
                    'fade': round(float(r.get('fade_384') or 0.0), 3),
                    'musiq': round(float(r.get('musiq') or 0.0), 2),
                    'v3_crop': int(is_v3c),
                    'v4_crop': int(is_v4c),
                    'cluster': r.get('v3_scene_cluster_id', ''),
                })
        return items

    if mode == 'lowfade1223':
        with open(MANIFEST_4F_CSV, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r.get('reject_bucket') != '04_low_fade_lt195':
                    continue
                src = r['source']
                fn = r['filename']
                fade = round(float(r.get('fade_384') or 0.0), 3)
                if fade >= 1.75:
                    tier = 'F175'
                elif fade >= 1.55:
                    tier = 'F155'
                else:
                    tier = 'F000'
                is_v4c = str(r.get('v4_cropped', '0')).lower() in ('1', 'true')
                is_v3c = str(r.get('v3_cropped', '0')).lower() in ('1', 'true')
                items.append({
                    'id': f'{src}/{fn}',
                    'disk_rel': r['path_rel'],
                    'tier': tier,
                    'source': src,
                    'name': fn,
                    'fade': fade,
                    'musiq': round(float(r.get('musiq') or 0.0), 2),
                    'v3_crop': int(is_v3c),
                    'v4_crop': int(is_v4c),
                    'cluster': r.get('v3_scene_cluster_id', ''),
                })
        return items

    with open(MANIFEST_CSV, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            src = r['source']
            rel = r['rel_v4']
            is_v4c = str(r.get('v4_cropped', '0')).lower() in ('1', 'true')
            is_v3c = str(r.get('v3_cropped', '0')).lower() in ('1', 'true')
            if mode == 'curated1593':
                if r['split'] != 'train' or r['in_curated'] != '1' or r['final_top'] == 'chosen':
                    continue
                if src == 'foggy_shipinsseg_realfog' or is_v4c:
                    tier = 'P0'
                elif src in P2_SOURCES:
                    tier = 'P2'
                elif src in P1_SOURCES:
                    tier = 'P1'
                else:
                    tier = 'P3'
                items.append({
                    'id': rel,
                    'disk_rel': f'train_curated/{rel}',
                    'tier': tier,
                    'source': src,
                    'name': os.path.basename(rel),
                    'fade': round(float(r.get('fade_384') or 0.0), 3),
                    'musiq': round(float(r.get('musiq') or 0.0), 2),
                    'v3_crop': int(is_v3c),
                    'v4_crop': int(is_v4c),
                    'cluster': r.get('v3_scene_cluster_id', ''),
                })
            elif mode == 'chosen801':
                if r['final_top'] != 'chosen':
                    continue
                sp = r['split']  # val, test, train
                folder = 'train_chosen' if sp == 'train' else sp
                items.append({
                    'id': f'{folder}/{rel}',
                    'disk_rel': f'{folder}/{rel}',
                    'tier': folder,
                    'source': src,
                    'name': os.path.basename(rel),
                    'fade': round(float(r.get('fade_384') or 0.0), 3),
                    'musiq': round(float(r.get('musiq') or 0.0), 2),
                    'v3_crop': int(is_v3c),
                    'v4_crop': int(is_v4c),
                    'cluster': r.get('v3_scene_cluster_id', ''),
                })
            else:
                raise ValueError(f'Unknown mode: {mode}')
    return items


def _make_one_thumb(args):
    data_root, disk_rel, thumb_dir, width = args
    src_p = Path(data_root) / disk_rel
    dst_p = Path(thumb_dir) / (disk_rel + '.jpg')
    if dst_p.is_file() and dst_p.stat().st_size > 200:
        return True
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(src_p), cv2.IMREAD_COLOR)
    if im is None:
        return False
    h, w = im.shape[:2]
    if w > width:
        nh = max(1, int(round(h * (width / float(w)))))
        im = cv2.resize(im, (width, nh), interpolation=cv2.INTER_AREA)
    tmp_p = str(dst_p) + '.tmp.jpg'
    ok = cv2.imwrite(tmp_p, im, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if ok:
        os.replace(tmp_p, str(dst_p))
    return ok


def prebuild_thumbs(items, data_root: Path, thumb_dir: Path, width=480, workers=3):
    t0 = time.time()
    thumb_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        (str(data_root), it['disk_rel'], str(thumb_dir), width)
        for it in items
        if not (thumb_dir / (it['disk_rel'] + '.jpg')).is_file()
    ]
    if not missing:
        print(f'[THUMBS] All {len(items)} thumbnails already cached in {thumb_dir}', flush=True)
        return
    print(f'[THUMBS] Building {len(missing)}/{len(items)} thumbnails ({width}px JPEG Q82, workers={workers})...', flush=True)
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ok in pool.map(_make_one_thumb, missing):
            if ok:
                ok_cnt += 1
    print(f'[THUMBS] Built {ok_cnt}/{len(missing)} in {time.time() - t0:.1f}s', flush=True)


class ReviewStore:
    def __init__(self, path: Path, action_mode: str = 'reject'):
        self.path = path
        self.action_mode = action_mode
        self.mark_key = 'rescued' if action_mode == 'rescue' else 'rejected'
        self.lock = threading.Lock()
        self.data = {'marked': {}, 'reviewed': {}, 'history': []}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    raw_m = loaded.get(self.mark_key)
                    if raw_m is None:
                        raw_m = loaded.get('rejected', {})
                    self.data['marked'] = dict(raw_m or {})
                    self.data['reviewed'] = dict(loaded.get('reviewed', {}))
                    self.data['history'] = list(loaded.get('history', []))[-500:]
            except Exception as e:
                print(f'[WARN] Failed to parse existing {path}: {e}', file=sys.stderr)

    def _save_locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(self.path) + '.tmp'
        payload = {
            'mode': self.action_mode,
            'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            f'{self.mark_key}_count': len(self.data['marked']),
            'reviewed_count': len(self.data['reviewed']),
            self.mark_key: self.data['marked'],
            'reviewed': self.data['reviewed'],
            'history': self.data['history'][-200:],
        }
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, str(self.path))

    def snapshot(self):
        with self.lock:
            m = dict(self.data['marked'])
            r = dict(self.data['reviewed'])
            return {
                'marked': m,
                'reviewed': r,
                'marked_count': len(m),
                'reviewed_count': len(r),
                self.mark_key: m,
                f'{self.mark_key}_count': len(m),
            }

    def decide(self, img_id: str, action: str, reason: str = ''):
        with self.lock:
            prev_mark = self.data['marked'].get(img_id)
            prev_rev = self.data['reviewed'].get(img_id)
            default_r = '轻雾' if self.action_mode == 'rescue' else '无雾'
            if action in ('mark', 'reject', 'rescue'):
                self.data['marked'][img_id] = reason or default_r
                self.data['reviewed'][img_id] = 1
            elif action in ('clear', 'keep', 'leave', 'unrescue'):
                self.data['marked'].pop(img_id, None)
                self.data['reviewed'][img_id] = 1
            elif action == 'unmark':
                self.data['marked'].pop(img_id, None)
                self.data['reviewed'].pop(img_id, None)
            self.data['history'].append({
                'id': img_id, 'prev_mark': prev_mark, 'prev_rev': prev_rev,
                'action': action, 'reason': reason, 'ts': int(time.time()),
            })
            self._save_locked()
            return {'marked_count': len(self.data['marked']), 'reviewed_count': len(self.data['reviewed'])}

    def mark_page_reviewed(self, ids):
        with self.lock:
            for img_id in ids:
                self.data['reviewed'][img_id] = 1
            self._save_locked()
            return {'marked_count': len(self.data['marked']), 'reviewed_count': len(self.data['reviewed'])}

    def undo(self):
        with self.lock:
            if not self.data['history']:
                return {'undone': None, 'marked_count': len(self.data['marked']), 'reviewed_count': len(self.data['reviewed'])}
            h = self.data['history'].pop()
            img_id = h['id']
            prev_m = h.get('prev_mark', h.get('prev_rej'))
            if prev_m is None:
                self.data['marked'].pop(img_id, None)
            else:
                self.data['marked'][img_id] = prev_m
            if h.get('prev_rev') is None:
                self.data['reviewed'].pop(img_id, None)
            else:
                self.data['reviewed'][img_id] = h['prev_rev']
            self._save_locked()
            return {
                'undone': img_id,
                'new_mark': self.data['marked'].get(img_id),
                'new_rev': self.data['reviewed'].get(img_id),
                'marked_count': len(self.data['marked']),
                'reviewed_count': len(self.data['reviewed']),
            }


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MaritimeRealHazy V4 极速复核</title>
<style>
  :root {
    --bg: #0f141b; --panel: #171f2b; --card: #1c2635; --border: #2a374b;
    --text: #e8eef6; --muted: #93a4ba; --accent: #4da3ff; --danger: #ff4d5e;
    --ok: #2ecc71; --warn: #f5b041;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  header {
    position: sticky; top: 0; z-index: 50; background: rgba(23,31,43,0.96);
    backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 10px 16px;
  }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .row + .row { margin-top: 8px; }
  .brand { font-weight: 700; font-size: 15px; color: #fff; margin-right: 6px; }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab {
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    padding: 5px 10px; border-radius: 7px; cursor: pointer; font-size: 13px;
  }
  .tab.active { background: var(--accent); border-color: var(--accent); color: #071320; font-weight: 700; }
  .tab .cnt { opacity: 0.85; font-size: 12px; margin-left: 4px; }
  .pill {
    background: #121a24; border: 1px solid var(--border); color: var(--muted);
    padding: 4px 9px; border-radius: 99px; font-size: 12px;
  }
  .pill b { color: #fff; }
  .pill.danger b { color: var(--danger); }
  .pill.ok b { color: var(--ok); }
  select, button {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 9px; font-size: 13px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  .reason-btn.active { background: var(--danger); border-color: var(--danger); color: #fff; font-weight: 700; }
  .reason-btn.rescue-active { background: var(--ok); border-color: var(--ok); color: #051b0e; font-weight: 700; }
  .btn-ok { border-color: #26784a; color: #7ef2ad; }
  .btn-ok:hover { background: #1c4a31; }
  .spacer { flex: 1; }
  main { padding: 12px 16px 40px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 10px; }
  .grid.dense { grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); }
  .grid.large { grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); }
  .card {
    position: relative; background: var(--card); border: 2px solid var(--border);
    border-radius: 9px; overflow: hidden; cursor: pointer; user-select: none;
    transition: border-color .1s, box-shadow .1s;
  }
  .card:hover { border-color: var(--accent); }
  .card.reviewed { border-color: #275b3e; }
  .card.reviewed-leave { border-color: #3a4a60; opacity: 0.72; }
  .card.rejected { border-color: var(--danger); }
  .card.rejected img { opacity: 0.28; filter: grayscale(70%); }
  .card.rescued { border-color: var(--ok); box-shadow: 0 0 0 1px rgba(46, 204, 113, 0.55); }
  .thumb-wrap { position: relative; aspect-ratio: 16 / 10; background: #0a0e13; overflow: hidden; }
  .thumb-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .rej-banner { display: none; position: absolute; inset: 0; align-items: center; justify-content: center; pointer-events: none; }
  .card.rejected .rej-banner { display: flex; }
  .card.rescued .rej-banner { display: flex; align-items: flex-end; justify-content: center; padding-bottom: 8px; }
  .rej-tag {
    background: rgba(255, 77, 94, 0.92); color: #fff; font-weight: 800; font-size: 15px;
    padding: 5px 14px; border-radius: 6px; letter-spacing: 1px; box-shadow: 0 2px 10px rgba(0,0,0,0.45);
  }
  .card.rescued .rej-tag {
    background: rgba(26, 175, 92, 0.94); color: #fff; font-size: 13px; padding: 4px 12px; letter-spacing: 0.5px;
  }
  .badge-tl { position: absolute; top: 6px; left: 6px; display: flex; gap: 4px; pointer-events: none; }
  .b {
    background: rgba(10,14,19,0.78); color: #dce7f5; font-size: 11px; padding: 2px 6px; border-radius: 4px;
    border: 1px solid rgba(255,255,255,0.12);
  }
  .b.crop { background: rgba(245, 176, 65, 0.92); color: #191202; font-weight: 700; }
  .b.ok { background: rgba(46, 204, 113, 0.85); color: #051b0e; font-weight: 700; }
  .zoom-btn {
    position: absolute; top: 6px; right: 6px; background: rgba(10,14,19,0.82); color: #fff;
    border: 1px solid rgba(255,255,255,0.22); border-radius: 5px; padding: 2px 7px; font-size: 12px; z-index: 3;
  }
  .zoom-btn:hover { background: var(--accent); color: #071320; }
  .meta { padding: 6px 8px; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; gap: 6px; }
  .meta .fn { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #cfdbe9; }
  .pager { display: flex; align-items: center; justify-content: center; gap: 10px; margin: 18px 0 8px; }
  #modal { display: none; position: fixed; inset: 0; z-index: 100; background: rgba(6,9,13,0.92); flex-direction: column; }
  #modal.open { display: flex; }
  .m-bar { display: flex; align-items: center; gap: 10px; padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .m-body { flex: 1; overflow: auto; display: flex; align-items: center; justify-content: center; padding: 14px; }
  .m-body.native { align-items: flex-start; justify-content: flex-start; }
  #mImg { max-width: 100%; max-height: 100%; object-fit: contain; cursor: zoom-in; }
  .m-body.native #mImg { max-width: none; max-height: none; cursor: zoom-out; }
  .toast {
    position: fixed; bottom: 16px; right: 16px; background: #1e2a3a; border: 1px solid var(--accent);
    color: #fff; padding: 8px 14px; border-radius: 8px; font-size: 13px; opacity: 0;
    transition: opacity .2s; pointer-events: none; z-index: 120;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<header>
  <div class="row">
    <span class="brand" id="brandTitle">V4 复核</span>
    <div class="tabs" id="tabs"></div>
    <div class="spacer"></div>
    <span class="pill ok">已审 <b id="stRev">0</b> / <b id="stTot">0</b></span>
    <span class="pill danger" id="pillMark"><span id="lblMark">已剔除</span> <b id="stMark">0</b></span>
    <span class="pill"><span id="lblRest">预计保留</span> <b id="stRest">0</b></span>
  </div>
  <div class="row">
    <span id="hintTxt" style="color:var(--muted);font-size:12px;">单击卡片=剔除/恢复，默认理由(快捷键1-5):</span>
    <div id="reasons" class="row" style="gap:4px;"></div>
    <select id="srcSel"><option value="">全部来源</option></select>
    <select id="filterSel">
      <option value="all">显示全部</option>
      <option value="unreviewed">仅看未审</option>
      <option value="unmarked" id="optUnmarked">仅看保留</option>
      <option value="marked" id="optMarked">仅看已剔除</option>
    </select>
    <select id="sortSel">
      <option value="fade_asc">FADE 升序（最浅/疑无雾排最前）</option>
      <option value="fade_desc">FADE 降序（重雾排最前）</option>
      <option value="musiq_asc">MUSIQ 升序（糊图排最前）</option>
      <option value="name">来源 + 文件名</option>
    </select>
    <select id="sizeSel">
      <option value="normal">中图 60/页</option>
      <option value="dense">紧凑 80/页</option>
      <option value="large">大图 36/页</option>
    </select>
    <div class="spacer"></div>
    <button class="btn-ok" id="markPageBtn">✓ 本页标为已审</button>
    <button id="undoBtn">↶ 撤回 (Z)</button>
  </div>
</header>

<main>
  <div class="pager" id="pagerTop"></div>
  <div class="grid" id="grid"></div>
  <div class="pager" id="pagerBot"></div>
</main>

<div id="modal">
  <div class="m-bar">
    <b id="mTitle"></b>
    <span class="pill" id="mInfo"></span>
    <div class="spacer"></div>
    <button id="mZoomBtn">切换 1:1 原像素</button>
    <button id="mToggleRejBtn" style="border-color:var(--danger);color:#ff8a95;">剔除 / 保留</button>
    <button id="mCloseBtn">关闭 (Esc)</button>
  </div>
  <div class="m-body" id="mBody"><img id="mImg" alt="full" /></div>
</div>
<div class="toast" id="toast"></div>

<script>
let ACTION_MODE = "reject";
let REASONS = ["无雾", "糊图", "水印", "假雾", "非海面"];
let TIERS = [];
let ALL_ITEMS = [];
let MARKED = {};
let REVIEWED = {};
let curTier = "ALL";
let curReason = REASONS[0];
let curPage = 1;
let curList = [];
let modalItem = null;

function isRescue() { return ACTION_MODE === "rescue"; }

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 1600);
}

function pageSize() {
  const s = document.getElementById("sizeSel").value;
  return s === "dense" ? 80 : (s === "large" ? 36 : 60);
}

function buildReasons() {
  const box = document.getElementById("reasons");
  box.innerHTML = "";
  const cls = isRescue() ? " rescue-active" : " active";
  REASONS.forEach((r, idx) => {
    const b = document.createElement("button");
    b.className = "reason-btn" + (r === curReason ? cls : "");
    b.textContent = `${idx + 1}:${r}`;
    b.onclick = () => { curReason = r; buildReasons(); };
    box.appendChild(b);
  });
}

function buildTabs() {
  const box = document.getElementById("tabs");
  box.innerHTML = "";
  const counts = { ALL: ALL_ITEMS.length };
  const revCnt = { ALL: 0 };
  for (const [k] of TIERS) { if (k !== "ALL") { counts[k] = 0; revCnt[k] = 0; } }
  for (const it of ALL_ITEMS) {
    counts[it.tier] = (counts[it.tier] || 0) + 1;
    if (REVIEWED[it.id]) { revCnt[it.tier] = (revCnt[it.tier] || 0) + 1; revCnt.ALL++; }
  }
  for (const [k, label] of TIERS) {
    const b = document.createElement("button");
    b.className = "tab" + (curTier === k ? " active" : "");
    b.innerHTML = `${label}<span class="cnt">${revCnt[k] || 0}/${counts[k] || 0}</span>`;
    b.onclick = () => { curTier = k; curPage = 1; populateSources(); render(); };
    box.appendChild(b);
  }
  const markN = Object.keys(MARKED).length;
  const revN = Object.keys(REVIEWED).length;
  document.getElementById("stRev").textContent = revN;
  document.getElementById("stTot").textContent = ALL_ITEMS.length;
  document.getElementById("stMark").textContent = markN;
  document.getElementById("stRest").textContent = ALL_ITEMS.length - markN;
}

function populateSources() {
  const sel = document.getElementById("srcSel");
  const prev = sel.value;
  const set = new Set();
  for (const it of ALL_ITEMS) {
    if (curTier === "ALL" || it.tier === curTier) set.add(it.source);
  }
  sel.innerHTML = `<option value="">全部来源 (${set.size})</option>`;
  [...set].sort().forEach(s => {
    const o = document.createElement("option");
    o.value = s; o.textContent = s;
    sel.appendChild(o);
  });
  if (set.has(prev)) sel.value = prev;
}

function getFiltered() {
  const src = document.getElementById("srcSel").value;
  const flt = document.getElementById("filterSel").value;
  const srt = document.getElementById("sortSel").value;
  let arr = ALL_ITEMS.filter(it => {
    if (curTier !== "ALL" && it.tier !== curTier) return false;
    if (src && it.source !== src) return false;
    const isM = !!MARKED[it.id];
    const isRev = !!REVIEWED[it.id];
    if (flt === "marked" && !isM) return false;
    if (flt === "unmarked" && isM) return false;
    if (flt === "unreviewed" && isRev) return false;
    return true;
  });
  if (srt === "fade_asc") arr.sort((a, b) => a.fade - b.fade || a.id.localeCompare(b.id));
  else if (srt === "fade_desc") arr.sort((a, b) => b.fade - a.fade || a.id.localeCompare(b.id));
  else if (srt === "musiq_asc") arr.sort((a, b) => a.musiq - b.musiq || a.id.localeCompare(b.id));
  else arr.sort((a, b) => a.id.localeCompare(b.id));
  return arr;
}

function renderPager(el, totalPages, totalItems) {
  el.innerHTML = "";
  const prev = document.createElement("button");
  prev.textContent = "← 上一页";
  prev.disabled = curPage <= 1;
  prev.onclick = () => { curPage--; render(); window.scrollTo({ top: 0, behavior: "instant" }); };

  const next = document.createElement("button");
  next.textContent = "下一页 →";
  next.disabled = curPage >= totalPages;
  next.onclick = () => { curPage++; render(); window.scrollTo({ top: 0, behavior: "instant" }); };

  const info = document.createElement("span");
  info.className = "pill";
  info.innerHTML = `第 <b>${curPage}</b> / <b>${totalPages}</b> 页（当前筛选 <b>${totalItems}</b> 张）`;

  el.append(prev, info, next);
}

async function toggleCard(it, cardEl) {
  const isM = !!MARKED[it.id];
  const action = isM ? "clear" : "mark";
  const reason = isM ? "" : curReason;
  if (action === "mark") { MARKED[it.id] = reason; REVIEWED[it.id] = 1; }
  else { delete MARKED[it.id]; REVIEWED[it.id] = 1; }
  updateCardDOM(it, cardEl);
  buildTabs();
  try {
    await fetch("/api/decide", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: it.id, action, reason }),
    });
  } catch (e) {
    toast("保存失败，请检查 SSH 转发！");
  }
}

function updateCardDOM(it, cardEl) {
  if (!cardEl) return;
  const m = MARKED[it.id];
  const rev = REVIEWED[it.id];
  if (isRescue()) {
    cardEl.classList.toggle("rescued", !!m);
    cardEl.classList.toggle("reviewed-leave", !!rev && !m);
    cardEl.classList.remove("rejected", "reviewed");
  } else {
    cardEl.classList.toggle("rejected", !!m);
    cardEl.classList.toggle("reviewed", !!rev && !m);
    cardEl.classList.remove("rescued", "reviewed-leave");
  }
  const tag = cardEl.querySelector(".rej-tag");
  if (tag) tag.textContent = m ? (isRescue() ? `✓ 捞回 train · ${m}` : `已剔除 · ${m}`) : "";
  const okb = cardEl.querySelector(".b.ok");
  if (okb) okb.style.display = (rev && !m) ? "" : "none";
}

function updateModalBtn(it) {
  const btn = document.getElementById("mToggleRejBtn");
  const m = !!MARKED[it.id];
  if (isRescue()) {
    btn.style.borderColor = m ? "var(--danger)" : "var(--ok)";
    btn.style.color = m ? "#ff8a95" : "#7ef2ad";
    btn.textContent = m ? "取消捞回（放回 reject）" : `✓ 捞回进 train (${curReason})`;
  } else {
    btn.style.borderColor = "var(--danger)";
    btn.style.color = "#ff8a95";
    btn.textContent = m ? "恢复保留" : `标为剔除 (${curReason})`;
  }
}

function openModal(it) {
  modalItem = it;
  const m = document.getElementById("modal");
  const body = document.getElementById("mBody");
  body.classList.remove("native");
  document.getElementById("mTitle").textContent = it.id;
  document.getElementById("mInfo").textContent = `${it.tier} | FADE=${it.fade} | MUSIQ=${it.musiq}${it.v3_crop ? " | v3裁" : ""}${it.v4_crop ? " | v4裁" : ""}`;
  document.getElementById("mImg").src = "/full/" + encodeURI(it.id);
  updateModalBtn(it);
  m.classList.add("open");
}

function closeModal() {
  document.getElementById("modal").classList.remove("open");
  document.getElementById("mImg").src = "";
  modalItem = null;
}

function render() {
  buildTabs();
  curList = getFiltered();
  const ps = pageSize();
  const totalPages = Math.max(1, Math.ceil(curList.length / ps));
  if (curPage > totalPages) curPage = totalPages;
  const slice = curList.slice((curPage - 1) * ps, curPage * ps);

  renderPager(document.getElementById("pagerTop"), totalPages, curList.length);
  renderPager(document.getElementById("pagerBot"), totalPages, curList.length);

  const grid = document.getElementById("grid");
  const sz = document.getElementById("sizeSel").value;
  grid.className = "grid" + (sz === "normal" ? "" : " " + sz);
  grid.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const it of slice) {
    const card = document.createElement("div");
    card.className = "card";
    card.dataset.id = it.id;
    const m = MARKED[it.id];
    const rev = REVIEWED[it.id];
    if (isRescue()) {
      if (m) card.classList.add("rescued");
      else if (rev) card.classList.add("reviewed-leave");
    } else {
      if (m) card.classList.add("rejected");
      else if (rev) card.classList.add("reviewed");
    }

    const bannerTxt = m ? (isRescue() ? ("✓ 捞回 train · " + m) : ("已剔除 · " + m)) : "";
    card.innerHTML = `
      <div class="thumb-wrap">
        <img loading="lazy" decoding="async" src="/thumb/${encodeURI(it.id)}" alt="" />
        <div class="badge-tl">
          <span class="b">F:${it.fade}</span>
          <span class="b">M:${it.musiq}</span>
          ${it.v3_crop ? '<span class="b crop">v3裁</span>' : ''}
          ${it.v4_crop ? '<span class="b crop">v4裁</span>' : ''}
          <span class="b ok" style="${(rev && !m) ? '' : 'display:none'}">已审</span>
        </div>
        <button class="zoom-btn" title="查看原图 / 1:1">🔍</button>
        <div class="rej-banner"><span class="rej-tag">${bannerTxt}</span></div>
      </div>
      <div class="meta">
        <span class="fn" title="${it.id}">${it.name}</span>
        <span>${it.source.slice(0, 12)}</span>
      </div>`;
    card.onclick = () => toggleCard(it, card);
    card.querySelector(".zoom-btn").onclick = (ev) => { ev.stopPropagation(); openModal(it); };
    card.oncontextmenu = (ev) => { ev.preventDefault(); openModal(it); };
    frag.appendChild(card);
  }
  grid.appendChild(frag);
}

document.getElementById("srcSel").onchange = () => { curPage = 1; render(); };
document.getElementById("filterSel").onchange = () => { curPage = 1; render(); };
document.getElementById("sortSel").onchange = () => { curPage = 1; render(); };
document.getElementById("sizeSel").onchange = () => { curPage = 1; render(); };

document.getElementById("markPageBtn").onclick = async () => {
  const ps = pageSize();
  const slice = curList.slice((curPage - 1) * ps, curPage * ps);
  const ids = slice.map(x => x.id);
  ids.forEach(id => { REVIEWED[id] = 1; });
  render();
  await fetch("/api/mark_reviewed", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ids }),
  });
  toast(`已标记本页 ${ids.length} 张为已审`);
};

async function doUndo() {
  const r = await (await fetch("/api/undo", { method: "POST" })).json();
  if (!r.undone) { toast("没有可撤回的操作"); return; }
  if (r.new_mark) MARKED[r.undone] = r.new_mark; else delete MARKED[r.undone];
  if (r.new_rev) REVIEWED[r.undone] = r.new_rev; else delete REVIEWED[r.undone];
  const card = document.querySelector(`.card[data-id="${CSS.escape(r.undone)}"]`);
  const it = ALL_ITEMS.find(x => x.id === r.undone);
  if (card && it) updateCardDOM(it, card);
  buildTabs();
  toast("已撤回: " + r.undone.split("/").pop());
}
document.getElementById("undoBtn").onclick = doUndo;

document.getElementById("mCloseBtn").onclick = closeModal;
document.getElementById("mZoomBtn").onclick = () => document.getElementById("mBody").classList.toggle("native");
document.getElementById("mImg").onclick = () => document.getElementById("mBody").classList.toggle("native");
document.getElementById("mToggleRejBtn").onclick = async () => {
  if (!modalItem) return;
  const card = document.querySelector(`.card[data-id="${CSS.escape(modalItem.id)}"]`);
  await toggleCard(modalItem, card);
  updateModalBtn(modalItem);
};

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.key === "Escape") { closeModal(); return; }
  if (e.key >= "1" && e.key <= "5") { curReason = REASONS[Number(e.key) - 1]; buildReasons(); return; }
  if (e.key === "z" || e.key === "Z") { doUndo(); return; }
  if (!modalItem && e.key === "ArrowRight") {
    const tp = Math.max(1, Math.ceil(curList.length / pageSize()));
    if (curPage < tp) { curPage++; render(); window.scrollTo({ top: 0, behavior: "instant" }); }
  }
  if (!modalItem && e.key === "ArrowLeft") {
    if (curPage > 1) { curPage--; render(); window.scrollTo({ top: 0, behavior: "instant" }); }
  }
});

(async function init() {
  const data = await (await fetch("/api/init")).json();
  ACTION_MODE = data.action_mode || "reject";
  REASONS = data.reasons || REASONS;
  curReason = REASONS[0];
  document.getElementById("brandTitle").textContent = data.title || "V4 复核";
  document.title = data.title || "V4 复核";
  if (isRescue()) {
    document.getElementById("pillMark").className = "pill ok";
    document.getElementById("lblMark").textContent = "已捞回进 train";
    document.getElementById("lblRest").textContent = "留在 reject";
    document.getElementById("hintTxt").textContent = "【捞回模式】单击卡片=捞回进 train / 取消，默认标签(快捷键1-5):";
    document.getElementById("optUnmarked").textContent = "仅看留在 reject";
    document.getElementById("optMarked").textContent = "仅看已捞回 (进train)";
  }
  if (data.default_sort) {
    document.getElementById("sortSel").value = data.default_sort;
  }
  buildReasons();
  TIERS = data.tiers;
  curTier = TIERS[0][0];
  ALL_ITEMS = data.items;
  MARKED = data.state.marked || data.state.rejected || {};
  REVIEWED = data.state.reviewed || {};
  populateSources();
  render();
})();
</script>
</body>
</html>
"""


def make_handler(items, store: ReviewStore, data_root: Path, thumb_dir: Path, title: str, tiers,
                 action_mode: str = 'reject', reasons=None, default_sort: str = 'fade_asc'):
    id_to_disk = {it['id']: it['disk_rel'] for it in items}
    reasons = reasons or ['无雾', '糊图', '水印', '假雾', '非海面']

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, cache_sec=86400):
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(path))
            self.send_response(200)
            self.send_header('Content-Type', ctype or 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', f'public, max-age={cache_sec}')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = urllib.parse.urlsplit(self.path).path
            if p == '/' or p == '/index.html':
                body = HTML_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if p == '/api/init':
                self._send_json({
                    'title': title,
                    'action_mode': action_mode,
                    'reasons': reasons,
                    'default_sort': default_sort,
                    'tiers': tiers,
                    'items': items,
                    'state': store.snapshot(),
                })
                return
            if p == '/api/summary':
                st = store.snapshot()
                if action_mode == 'rescue':
                    self._send_json({
                        'title': title,
                        'action_mode': action_mode,
                        'total': len(items),
                        'rescued_count': st['marked_count'],
                        'reviewed_count': st['reviewed_count'],
                        'stay_reject_count': len(items) - st['marked_count'],
                        'decisions_path': str(store.path),
                    })
                else:
                    self._send_json({
                        'title': title,
                        'action_mode': action_mode,
                        'total': len(items),
                        'rejected_count': st['marked_count'],
                        'reviewed_count': st['reviewed_count'],
                        'kept_count': len(items) - st['marked_count'],
                        'decisions_path': str(store.path),
                    })
                return
            if p.startswith('/thumb/'):
                img_id = urllib.parse.unquote(p[len('/thumb/'):])
                disk_rel = id_to_disk.get(img_id)
                if not disk_rel:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                tp = thumb_dir / (disk_rel + '.jpg')
                if not tp.is_file():
                    _make_one_thumb((str(data_root), disk_rel, str(thumb_dir), 480))
                self._send_file(tp, cache_sec=86400)
                return
            if p.startswith('/full/'):
                img_id = urllib.parse.unquote(p[len('/full/'):])
                disk_rel = id_to_disk.get(img_id)
                if not disk_rel:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._send_file(data_root / disk_rel, cache_sec=3600)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            p = urllib.parse.urlsplit(self.path).path
            clen = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(clen) if clen > 0 else b'{}'
            try:
                body = json.loads(raw.decode('utf-8'))
            except Exception:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            if p == '/api/decide':
                img_id = body.get('id', '')
                if img_id not in id_to_disk:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                res = store.decide(img_id, body.get('action', 'reject'), body.get('reason', ''))
                self._send_json(res)
                return
            if p == '/api/mark_reviewed':
                ids = [x for x in body.get('ids', []) if x in id_to_disk]
                res = store.mark_page_reviewed(ids)
                self._send_json(res)
                return
            if p == '/api/undo':
                self._send_json(store.undo())
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['curated1593', 'chosen801', 'lowfade1223', 'final1515'], default='final1515')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8766)
    ap.add_argument('--thumb-width', type=int, default=480)
    ap.add_argument('--thumb-workers', type=int, default=3)
    ap.add_argument('--prebuild-only', action='store_true')
    args = ap.parse_args()

    action_mode = 'reject'
    reasons = ['无雾', '糊图', '水印', '假雾', '非海面']
    default_sort = 'fade_asc'
    data_root = V4_ROOT

    if args.mode == 'curated1593':
        title = 'V4 未审 train_curated 复核 (1,593 张)'
        tiers = [['P0', 'P0 必看'], ['P2', 'P2 小源'], ['P1', 'P1 clear源'], ['P3', 'P3 低风险'], ['ALL', '全部']]
        thumb_dir = V4_ROOT / '.review_thumbs'
        dec_path = V4_ROOT / 'manifests/v4_curated_manual_review.json'
    elif args.mode == 'chosen801':
        title = 'V4 chosen 复审：val (120) + test (150) + train_chosen (531)'
        tiers = [['val', 'val 验证集'], ['test', 'test 测试集'], ['train_chosen', 'train_chosen'], ['ALL', '全部 (801)']]
        thumb_dir = V4_ROOT / '.review_thumbs_chosen801'
        dec_path = V4_ROOT / 'manifests/v4_chosen801_manual_review.json'
    elif args.mode == 'lowfade1223':
        title = 'reject/04_low_fade_lt195 捞回复核 (1,223 张)'
        tiers = [
            ['F175', 'FADE 1.75-1.95 (最优先)'],
            ['F155', 'FADE 1.55-1.75'],
            ['F000', 'FADE < 1.55'],
            ['ALL', '全部 (1,223)'],
        ]
        thumb_dir = V4_ROOT / '.review_thumbs_lowfade1223'
        dec_path = V4_ROOT / 'manifests/v4_lowfade1223_rescue_review.json'
        action_mode = 'rescue'
        reasons = ['轻雾', '中雾', '浓雾', '远景海雾', '保留']
        default_sort = 'fade_desc'
    else:
        data_root = FINAL_ROOT
        title = 'MaritimeRealHazy 终审看板：val (151) + test (152) + train (1,212)'
        tiers = [['val', 'val 验证集'], ['test', 'test 测试集'], ['train', 'train 训练集'], ['ALL', '全部 (1,515)']]
        thumb_dir = FINAL_ROOT / '.review_thumbs_final1515'
        dec_path = FINAL_ROOT / 'manifests/final1515_manual_review.json'

    items = load_items(args.mode)
    print(f'[INIT] mode={args.mode} action={action_mode} root={data_root} loaded {len(items)} images', flush=True)
    prebuild_thumbs(items, data_root=data_root, thumb_dir=thumb_dir, width=args.thumb_width, workers=args.thumb_workers)
    if args.prebuild_only:
        return
    store = ReviewStore(dec_path, action_mode=action_mode)
    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(items, store, data_root, thumb_dir, title, tiers, action_mode, reasons, default_sort),
    )
    httpd.daemon_threads = True
    print(f'[READY] Serving {args.mode} on http://{args.host}:{args.port} (decisions -> {dec_path})', flush=True)
    httpd.serve_forever()


if __name__ == '__main__':
    main()
