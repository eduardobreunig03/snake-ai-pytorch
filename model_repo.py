import json
import os
import shutil
import torch
from datetime import datetime

REPO_DIR = './model_repo'
BG_SLOT  = 'background'


def slot_name(level, kind):
    return f'level_{level}_{kind}'


def _slot_dir(slot):
    return os.path.join(REPO_DIR, slot)


def save_slot(slot, model, config: dict):
    d = _slot_dir(slot)
    os.makedirs(d, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(d, 'model.pth'))
    meta = {**config, 'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M')}
    with open(os.path.join(d, 'config.json'), 'w') as f:
        json.dump(meta, f, indent=2)


def load_slot(slot):
    d = _slot_dir(slot)
    pth = os.path.join(d, 'model.pth')
    cfg = os.path.join(d, 'config.json')
    if not os.path.exists(pth) or not os.path.exists(cfg):
        return None
    state_dict = torch.load(pth, weights_only=True)
    with open(cfg) as f:
        config = json.load(f)
    return state_dict, config


def copy_slot(src_slot, dst_slot, extra_meta=None):
    """Copy a slot's files to another slot, optionally patching its config."""
    src = _slot_dir(src_slot)
    dst = _slot_dir(dst_slot)
    pth = os.path.join(src, 'model.pth')
    cfg = os.path.join(src, 'config.json')
    if not os.path.exists(pth):
        return False
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(pth, os.path.join(dst, 'model.pth'))
    meta = {}
    if os.path.exists(cfg):
        with open(cfg) as f:
            meta = json.load(f)
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(dst, 'config.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return True


def best_record_for_level(level):
    result = load_slot(slot_name(level, 'best'))
    return result[1].get('record', -1) if result else -1
