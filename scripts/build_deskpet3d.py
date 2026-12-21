# -*- coding: utf-8 -*-
# 把小柚 3D 桌宠提取进 Haru。
#
# 来源：作者本地的 3D 桌宠单文件（不在本仓库里），用命令行参数传进来。
# 单文件 three.js 3D 桌宠，角色是程序化建模（character.js 里现搭），
# 没有独立贴图资源，所以「提取」= 把整个单文件搬过来 + 注入 Haru 桥接层。
#
# 做两件事：
# 1. 把开场白（嘿嘿~ 我是小柚！戳我试试？）改成可以用 ?nogreet=1 关掉——
#    接进语音对话后这句话不该由桌宠自说，该由后端推事件。
# 2. 注入 <script src="haru-bridge.js"></script>：桥接层把 Haru 的
#    SSE（/events 台词、/speak 嘴型）转成这个 3D 角色的情绪和口型。
#
# 用法：
#     python scripts/build_deskpet3d.py <源 deskpet.html 路径>
#
# 桥接层是独立文件（ui/deskpet3d/haru-bridge.js），不进这个脚本：
# 改桥接逻辑不用重新提取。

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = None   # 由命令行参数给出，见 main()
DST_DIR = ROOT / 'ui' / 'deskpet3d'
DST = DST_DIR / 'deskpet3d.html'

Q = chr(34)


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if src is None or not src.is_file():
        print('用法: python scripts/build_deskpet3d.py <源 deskpet.html 路径>', file=sys.stderr)
        print('   源文件是作者本地的 3D 桌宠单文件，不在仓库里。', file=sys.stderr)
        print('   仓库里的 ui/deskpet3d/deskpet3d.html 已经是提取好的成品。', file=sys.stderr)
        return 1
    text = src.read_bytes().decode('utf-8')
    raw_len = len(text)

    # --- 1. 开场白改成可控 ---
    marker = 'setTimeout(()=>qe('
    i = text.find(marker)
    if i < 0:
        print('警告：没找到开场白那句，原样保留', file=sys.stderr)
    else:
        j = text.find('),600)', i)
        if j < 0:
            print('警告：开场白结构变了，原样保留', file=sys.stderr)
        else:
            arg = text[i + len(marker):j]
            new = ('setTimeout(()=>{if(!location.search.includes(' + Q + 'nogreet' + Q + '))' +
                   'qe(' + arg + ')},600)')
            text = text[:i] + new + text[j + len('),600)'):]
            print('已改写开场白（?nogreet=1 可关掉）')

    # --- 2. 注入桥接层 ---
    if 'haru-bridge.js' in text:
        print('已经注入过桥接层，跳过')
    else:
        if '</body>' not in text:
            print('源文件里没有 </body>', file=sys.stderr)
            return 1
        text = text.replace('</body>',
                        '<script src=' + Q + 'haru-bridge.js' + Q + '></script></body>', 1)
        print('已注入 haru-bridge.js')

    DST_DIR.mkdir(parents=True, exist_ok=True)
    DST.write_bytes(text.encode('utf-8'))
    print('写出 %s（%d -> %d 字节）' % (DST, raw_len, len(text)))

    bridge = DST_DIR / 'haru-bridge.js'
    if bridge.is_file():
        print('桥接层 %s（%d 字节）' % (bridge, bridge.stat().st_size))
    else:
        print('注意：桥接层 %s 不存在' % bridge, file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
