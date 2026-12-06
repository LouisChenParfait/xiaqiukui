# Assemble a local CUDA 13 toolkit from the Windows component archives.
#
# The CUDA toolkit installed on this machine (12.8) cannot compile with the
# Visual Studio 2026 compiler: its cudafe++ crashes on the newer MSVC headers.
# The Windows component archives of a newer CUDA release are plain zip files,
# so they can be unpacked into a folder and used as a toolkit without
# installing anything system-wide.
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

REDIST = 'https://developer.download.nvidia.com/compute/cuda/redist/'
COMPONENTS = ('cuda_crt', 'cccl', 'cuda_nvcc', 'cuda_cudart', 'cuda_cuobjdump',
             'cuda_nvml_dev', 'libnvvm', 'libcublas')


def download(url: str, target: Path) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=120) as response, target.open('wb') as out:
        shutil.copyfileobj(response, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', default='13.4.3', help='CUDA release label, e.g. 13.4.3')
    parser.add_argument('--toolkit', type=Path, default=Path('models/.haru_llama/cuda13'),
                        help='where the toolkit is assembled')
    args = parser.parse_args()
    toolkit = args.toolkit.resolve()
    manifest = json.loads(urllib.request.urlopen(REDIST + 'redistrib_' + args.release + '.json', timeout=60).read())
    for name in COMPONENTS:
        entry = manifest.get(name)
        if not entry:
            print('skip', name, '(not in manifest)')
            continue
        win = entry.get('windows-x86_64')
        if not win:
            print('skip', name, '(no windows build)')
            continue
        url = REDIST + win['relative_path']
        archive = toolkit.parent / (name + '.zip')
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            print('download', url)
            download(url, archive)
        print('extract', name)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if member.endswith('/'):
                    continue
                parts = Path(member).parts
                if len(parts) < 2:
                    continue
                rel = Path(*parts[1:])
                out = toolkit / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, out.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
    print('toolkit at', toolkit)


if __name__ == '__main__':
    main()