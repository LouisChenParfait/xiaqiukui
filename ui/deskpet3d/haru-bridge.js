// haru-bridge.js — 把 Haru 后端的 SSE 接到这个 3D 角色上。
//
// Haru 的两条 SSE：
//   /events  {text, kind, state}  —— 她说的整句 + 事件类型 + agent 状态
//   /speak   {state, p, lv}        —— start/frame/end + 该帧的字 + 当前帧音量
//
// 这一版解决老大提的四件事：
//
//   1. 气泡被切字
//      原版：气泡 transform:translate(-50%,-100%)，锚点钉在头顶正上方往上长。
//      桌宠窗口只有 260x360，气泡两行时顶边就跑到窗口外面去了，
//      于是「上面一行被切掉」。这里把气泡字号收紧、往下挪 14px，
//      再加一个每帧的边界修正：放不下就整块压回窗口里，箭头自动隐藏。
//
//   2. 表情/动作不跟内容联动
//      原版只有「命中情绪词」才换脸，而且动作（wave/nod/shake…）压根没用上。
//      这里改成：内置解析器（llmParser）出的 emotion/params/micro/action 全用；
//      没命中情绪词时按语气兜底（问句=专注、感叹=兴奋、否定=轻皱…），
//      不再让脸卡在上一个表情上；动作按语义选，但有冷却、且说话中不抢口型。
//
//   3. 口型对不上语音
//      原版有个 0.2 的「地板」+ 一段 sin 假动作，嘴一直在假动。
//      这里改成：音量做包络（起音快、收音慢）驱动开合，静音帧闭嘴，
//      该帧的字驱动嘴形（圆唇字窄、开口字宽）。
//
//   4. 眼神追不上鼠标
//      原版页面只在 260x360 的 canvas 里收 pointermove，
//      老大在屏幕别处动鼠标她根本不知道。这里留了 setGaze() 入口，
//      由桌面壳（pet_window.py）把**全屏**鼠标位置换算成朝向推进来。
//      说话时面朝前；不说话时优先追鼠标，没有鼠标信息就交给页面自己游走。
//
// 页面从后端同源加载时走 location.origin；从 file:// 加载时用 ?port= 指定后端端口。

(function () {
  'use strict';

  var Q = new URLSearchParams(location.search);
  var PORT = Q.get('port') || '8999';
  var BASE = (location.protocol === 'http:' || location.protocol === 'https:')
    ? location.origin
    : ('http://127.0.0.1:' + PORT);

  // ---------- 隐藏调参面板 + 气泡样式收紧 ----------
  var st = document.createElement('style');
  st.textContent = [
    '#toggle{display:none!important}',
    '#fps{display:none!important}',
    '#panel{display:none!important}',
    // 气泡：字小一点、padding 紧一点，三行也塞得进 260 宽的窗口
    //
    // width:max-content 这条很关键。
    // 气泡是 position:fixed + left 定位 + width:auto —— 浏览器会把宽度
    // 算成「视口宽 - left」（260 - 130 = 130px），而不是撑满 max-width，
    // 于是它一直是根细长条，每行只塞得下 7 个字，一句话能撑到 20 多行、
    // 400+px 高，直接把她整个罩住（老大报的「文字遮住她」）。
    // max-content 让宽度只由内容决定（再被 max-width 夹住），
    // 每行能放 17 个字。
    '#bubble{font-size:13px;line-height:1.35;padding:7px 11px;',
    '        border-width:2px;border-radius:15px;box-sizing:border-box;',
    '        width:max-content;max-width:240px;min-width:0;',
    '        overflow:visible;}',
    // 往下挪 14px：气泡别贴着头顶往上顶，给上面留出空间
    '#bubble{transform:translate(-50%,calc(-100% + 14px))}',
    // 被挤到窗口里的时候箭头就没地方指了 -> 去掉
    '#bubble.haru-clipped:after,#bubble.haru-clipped:before{display:none}'
  ].join('');
  document.head.appendChild(st);

  // ---------- 预览模式提示 ----------
  //
  // 浏览器里直接打开这个页面（不带 transparent=1）时，页面按「给人看」的
  // 设计显示米白渐变底 —— 老大看到会以为「背景怎么不透明了」。
  // 桌宠本体用的是带 transparent=1 的地址，在桌面上是逐像素透明的。
  // 这里挂一条小提示，说清楚这是预览。
  if (!/([?&])transparent=1/.test(location.search)) {
    var tip = document.createElement('div');
    tip.textContent = '预览模式 · 桌宠在桌面上是逐像素透明的，这里的米白底只是给人看的背景';
    tip.style.cssText = 'position:fixed;left:0;right:0;top:0;z-index:99;'
      + 'font:12px/1.6 "Microsoft YaHei",sans-serif;color:#8a6a72;'
      + 'background:rgba(255,255,255,.72);padding:6px 10px;text-align:center;'
      + 'pointer-events:none';
    try {
      document.body.appendChild(tip);
    } catch (e) { /* body 还没建好就算了 */ }
  }

  // ---------- 去掉地面投影 ----------
  // main.js 无条件加了一块 ShadowMaterial 地面（不透明背景时是 nice 的落影，
  // 透明背景下就变成身边一团灰色污渍）。桌宠要的是干净的一只小柚，
  // 脚下那个 blobShadow 接触阴影留着（那个是对的），只去掉大块地面投影。
  function dropGroundShadow() {
    try {
      var scene = window.pet._debug.scene;
      var kill = [];
      scene.traverse(function (o) {
        if (o.isMesh && o.material && o.material.type === 'ShadowMaterial') kill.push(o);
      });
      kill.forEach(function (o) { scene.remove(o); });
      return kill.length;
    } catch (e) { return 0; }
  }

  // ---------- 说话状态 ----------
  var speaking = false;      // 后端说她正在出声
  var level = 0;             // 平滑后的嘴张开程度 0~1
  var levelAt = 0;           // 最后一次收到 frame 的时刻
  var nowMs = function () {
    return (window.performance && performance.now) ? performance.now() : Date.now();
  };

  // ---------- 眼神 ----------
  // gaze 由桌面壳推进来（-1~1，x 右正 y 上正）。
  // 没推的时候（gazeAt 过期）就不设，让页面自己随机游走。
  var gaze = null;           // {x, y}
  var gazeAt = 0;
  var GazeHold = 2.5;        // 每次刷新给的保持时长（秒）

  // ---------- 长期人设（性格记忆）----------
  // 后端把「她的性格基调」推过来，作为所有表情的底色。
  var persona = { text: '', params: null, at: 0 };

  // ---------- 气泡：自己管打字机 ----------
  //
  // 页面自带的 pet.say() 每次调用都会 clearInterval + textContent="" 重打一遍。
  // 而后端是把一句话**分片流式**发过来的（'对呀，得' -> '对呀，得教你' -> ...），
  // 每次都 say() 的话气泡不停从头开始，正式台词直接被冲掉。
  // 所以这里自己管：认出「这一片是上一片的延续」就接着打，是新句子才重开。
  var bubbleEl = null;
  var bubbleFull = '';        // 当前这句的完整文本
  var bubbleTyped = 0;        // 已经打出来的字数
  var bubbleTimer = null;     // 打字机
  var bubbleHideTimer = null; // 自动隐藏
  var bubbleLast = '';        // 上一片文本（判延续用）
  var bubbleLastKind = '';
  var bubbleDeadline = 0;     // 气泡最晚什么时候必须灭（毫秒时间戳，硬兜底）

  // 闲置闲聊（模型自己冒出来的）是背景音，不该把正式台词挤出气泡/表情
  var CHATTER_KINDS = { idle_long: 1, idle: 1, idle_short: 1 };
  // 闲置闲聊最多显示多少字。
  // 模型跑飞时闲话会变成一大坨（实测：重复几百字），
  // 气泡能撑到把她整个挡住 —— 闲话限长，正式台词不管
  // （老大要求过 7 行长句要完整可见）。
  var CHATTER_MAX_LEN = 60;
  // 她现在是不是在**自己嘀咕**（闲置闲聊）而不是在回话。
  // 嘀咕不算「正在回话」——老大戳她的时候照样要能出反应。
  var chatterSpeaking = false;
  var REAL_LINE_HOLD = 4000;  // 正式台词的保护期（毫秒）
  var realLineAt = 0;         // 上一句正式台词的时间
  var lastFrag = '';          // 上一片文本（判「还在流式扩展中」）
  var lastEmoText = '';       // 已经算过表情的文本（去重）

  function bubbleGet() {
    if (!bubbleEl) bubbleEl = document.getElementById('bubble');
    return bubbleEl;
  }

  // ---------- 气泡：高度自适应（别把她整个罩住）----------
  //
  // 台词一长，气泡能长到 300+px，把她整个挡住（老大报的「文字遮住她」）。
  // 260x360 的窗口里头顶上方只有 50 来 px，长文本本来就塞不下，
  // 所以：字号逐级降（13 -> 9px），尽量把整句完整放下；
  // 到最小字号还放不下，才截断加「…」。
  //
  // 注意气泡是用 opacity 控制显隐的（不是 display:none），
  // 所以 offsetHeight 一直量得到，测量可靠。
  var BUBBLE_MAX_RATIO = 0.40;   // 气泡最多占窗口高度的 40%（她至少露出下半身）
  var BUBBLE_FONTS = [13, 12, 11, 10, 9];
  var bubbleFontIdx = 0;
  var bubbleShown = 0;           // 实际显示了多少字（算显示时长用）

  function bubbleMaxH() {
    return Math.max(60, Math.floor(window.innerHeight * BUBBLE_MAX_RATIO));
  }

  // 最小字号还是放不下时，二分出「最多能放多少字」。
  // 直接停在超高的那一步会多出一行（最后一行只有几个字也占整行高），
  // 高度会超出上限十几像素；二分能让最终高度精确落在上限内。
  function bubbleMaxChars() {
    var el = bubbleGet();
    if (!el) return bubbleTyped;
    var maxh = bubbleMaxH();
    var lo = 1, hi = bubbleTyped, best = 0;
    while (lo <= hi) {
      var mid = (lo + hi) >> 1;
      // 省略号也算进去：它可能把最后一行挤到下一行去，
      // 不算的话最终高度会超出上限十几像素
      el.textContent = bubbleFull.slice(0, mid) + '…';
      if (el.offsetHeight <= maxh) { best = mid; lo = mid + 1; }
      else { hi = mid - 1; }
    }
    el.textContent = bubbleFull.slice(0, bubbleTyped);
    return best;
  }

  // 字号自适应。返回 false = 已经到最小字号还是放不下（该截断了）
  function bubbleFit() {
    var el = bubbleGet();
    if (!el) return true;
    var maxh = bubbleMaxH();
    while (bubbleFontIdx < BUBBLE_FONTS.length - 1) {
      el.style.fontSize = BUBBLE_FONTS[bubbleFontIdx] + 'px';
      if (el.offsetHeight <= maxh) return true;
      bubbleFontIdx++;
    }
    el.style.fontSize = BUBBLE_FONTS[bubbleFontIdx] + 'px';
    return el.offsetHeight <= maxh;
  }

  // 气泡隐藏：等**打完**再开始计时。
  // 之前在 bubblePush 里就 schedule 了 1.8 秒 —— 长句还在打字，
  // 气泡就淡出，字还在增长却看不见了（实测可见帧只有 104/400）。
  var bubbleLastTypeAt = 0;

  function bubbleScheduleHide() {
    if (bubbleHideTimer) clearTimeout(bubbleHideTimer);
    var delay = Math.max(1800, bubbleShown * 120);
    // 硬兜底：定时器万一丢了/被冲掉，每帧的截止时间也会把气泡灭掉
    bubbleDeadline = nowMs() + delay + 2500;
    bubbleHideTimer = setTimeout(function () {
      var el = bubbleGet();
      if (el) el.classList.remove('show');
    }, delay);
  }

  // 打字间隔：字越多打越快，别让人等半天
  function bubbleTypeDelay(len) {
    if (len > 120) return 16;
    if (len > 60) return 24;
    if (len > 30) return 34;
    return 45;
  }

  function bubblePush(text, kind) {
    var el = bubbleGet();
    if (!el) return false;
    var t = String(text || '');
    if (!t) return false;
    var chatter = !!(kind && CHATTER_KINDS[kind]);
    // 正式台词刚说过 -> 别让背景闲聊把气泡抢走。
    //
    // 但**只在气泡还亮着的时候**保护（2026-12-20 真机事故）：
    // 气泡都淡出了还拦着，她就在一直说话、气泡却永远停在那句旧话上，
    // 老大看着就是「无论说什么都只显示同一句话」。
    var showing = !!(el && el.classList.contains('show'));
    if (chatter && showing && (Date.now() - realLineAt) < REAL_LINE_HOLD) return false;
    // 跑飞的闲话别撑爆气泡（正式台词不截）
    if (chatter && t.length > CHATTER_MAX_LEN) {
      t = t.slice(0, CHATTER_MAX_LEN) + '…';
    }
    var cont = !!bubbleLast && t.indexOf(bubbleLast) === 0;
    if (!cont) {
      bubbleFull = t;
      bubbleTyped = 0;
      bubbleShown = 0;
      bubbleFontIdx = 0;               // 新句子回到 13px
      el.style.fontSize = '';
      if (bubbleTimer) { clearInterval(bubbleTimer); bubbleTimer = null; }
    } else {
      bubbleFull = t;
    }
    bubbleLast = t;
    bubbleLastKind = kind || '';
    el.classList.add('show');
    // 硬兜底截止时间：最慢 45ms/字打完 + 显示时长 + 余量。
    // 事故（2026-12-21）：隐藏只靠 bubbleScheduleHide 的 setTimeout，
    // 一旦它没排上或被冲掉，气泡就永远挂在头顶（「老大，请转。」镶死），
    // 只能改 DOM 才清得掉。每帧的 frame() 会按这个时间强制收掉。
    bubbleDeadline = nowMs() + bubbleFull.length * 45
      + Math.max(2600, bubbleFull.length * 120) + 2500;
    if (!bubbleTimer) {
      var typeDelay = bubbleTypeDelay(bubbleFull.length);
      bubbleTimer = setInterval(function () {
        if (bubbleTyped >= bubbleFull.length) {
          clearInterval(bubbleTimer);
          bubbleTimer = null;
          bubbleScheduleHide();
          return;
        }
        bubbleTyped++;
        el.textContent = bubbleFull.slice(0, bubbleTyped);
        bubbleShown = bubbleTyped;
        // 太高会把她整个罩住 -> 字号自适应；实在放不下就截断加「…」
        bubbleLastTypeAt = nowMs();
        if (!bubbleFit()) {
          var keep = bubbleMaxChars();     // 精确能放多少字（别多出一行）
          bubbleTyped = keep;
          bubbleShown = keep;
          el.textContent = bubbleFull.slice(0, keep) + '…';
          clearInterval(bubbleTimer);
          bubbleTimer = null;
          bubbleScheduleHide();
          return;
        }
      }, typeDelay);
    }
    // 注意：这里**不要**提前 schedule 隐藏 —— 打字机跑完时会自己 schedule。
    return true;
  }

  // 这一片是不是「整句到齐了」：
  //   句末标点 -> 到齐
  //   还在接着上一片变长 -> 没到齐（等）
  //   突然来的一整段（/say 一次性到达）-> 到齐
  function isWholeSentence(text, prevFrag) {
    if (!text) return false;
    if (/[。！？!?…]$/.test(text)) return true;
    if (prevFrag && text.indexOf(prevFrag) === 0) return false;
    return text.length >= 5;
  }

  // ---------- 气泡边界修正 ----------
  // 页面每帧把气泡钉在头顶上方（oi.style.top/left），
  // 我们在同一帧的稍后把它夹回窗口内：放不下就整块压下去，箭头隐藏。
  function bubbleKeepInView() {
    var b = document.getElementById('bubble');
    if (!b) return;
    if (!b.classList.contains('show')) return;
    var h = b.offsetHeight, w = b.offsetWidth;
    if (!h) return;
    var vw = window.innerWidth, vh = window.innerHeight;
    var t = parseFloat(b.style.top) || 0;
    var l = parseFloat(b.style.left) || 0;
    var nt = t, nl = l, clipped = false;
    // 顶部放不下 -> 压到刚好贴顶
    if (t - h < 2) { nt = h + 2; clipped = true; }
    if (nt > vh - 2) { nt = Math.max(2, vh - 2); clipped = true; }
    var half = w / 2 + 2;
    if (l - half < 2) nl = half;
    if (l + half > vw - 2) nl = vw - half;
    if (Math.abs(nt - t) > 0.5) b.style.top = nt + 'px';
    if (Math.abs(nl - l) > 0.5) b.style.left = nl + 'px';
    if (clipped) b.classList.add('haru-clipped');
    else b.classList.remove('haru-clipped');
  }

  // ---------- rig 猴补：口型 ----------
  // rig() 是这个角色每帧算表情参数的地方（emotion.js）。
  // 原版用 this.talking 加一个固定开合量，我们换成按真实音量。
  function patchRig() {
    var pet = window.pet;
    if (!pet || !pet._debug || !pet._debug.emo) return false;
    var emo = pet._debug.emo;
    if (emo.__haruRigPatched) return true;
    var orig = emo.rig.bind(emo);
    emo.rig = function (t) {
      var c = orig(t);
      var now = nowMs();
      // 320ms 没收到新帧 = 后端不推了（说完了）-> 闭嘴
      if (now - levelAt > 320) {
        level = 0;
        if (speaking) speaking = false;
      }
      if (speaking) {
        // 开合只由真实音量决定，没有「地板」，静音帧嘴是合上的
        var open = Math.max(0, Math.min(1, level));
        c.mouthOpen = Math.min(1, c.mouthOpen * 0.35 + open * 0.85);
        // 嘴形：圆唇字窄一点，开口字宽一点
        var wTarget = 0.40 + 0.26 * (1 - (window.__haruMouthRound || 0));
        c.mouthWidth = c.mouthWidth * 0.45 + wTarget * 0.55;
      } else {
        c.mouthOpen = c.mouthOpen * 0.55;
      }
      return c;
    };
    emo.__haruRigPatched = true;
    return true;
  }

  // ---------- 闪躲（dodge）的位移修正 ----------
  //
  // 页面自带的 dodge 在 260x360 的小窗口里有两个要命的问题：
  //
  //   1. 过程位移 0.5 个世界单位（≈60px），半个身子会被窗口切掉；
  //   2. 动作结束时把位移**永久累加**进 this.rootX：
  //        n.t>=n.dur && (this.rootX=(this.rootX||0)+e.x, this.action=null, ...)
  //      于是每闪躲一次她就永久偏 0.5，越躲越出画，回不到全身。
  //      （实测：闪躲两次 rootX 就到了 -1.0，人被切掉一大半。）
  //
  // 页面是 647KB 的压缩产物不能改，所以在 actionOffsets 上夹一道：
  //   - 过程位移缩到 35%（60px -> 21px，切不到身子）
  //   - 动作结束、rootX 被累加之后，原样还回去
  //
  // 页面自己「鼠标在她附近快速晃动就自动 dodge」的路径也走这里，一并修掉。
  var DODGE_SHIFT_SCALE = 0.35;
  var dodgeBase = null;   // 闪躲前的站位（动作结束后要还回去）

  function patchDodge() {
    var pet = window.pet && window.pet._debug && window.pet._debug.pet;
    if (!pet || !pet.actionOffsets) return false;
    if (pet.__haruDodgePatched) return true;
    var orig = pet.actionOffsets.bind(pet);
    pet.actionOffsets = function (dt) {
      var isDodge = !!(this.action && this.action.name === 'dodge');
      // 先记下闪躲前的站位（orig 还没动 rootX）
      if (isDodge && dodgeBase === null) {
        dodgeBase = this.rootX || 0;
      }
      var e = orig(dt);
      // 还在演 -> 过程位移压小
      if (isDodge && e && typeof e.x === 'number' && this.action) {
        e.x *= DODGE_SHIFT_SCALE;
      }
      // dodge 结束（或被别的动作打断）：页面已经把位移累加进 rootX 了，还回去
      if (dodgeBase !== null && (!this.action || this.action.name !== 'dodge')) {
        this.rootX = dodgeBase;
        dodgeBase = null;
      }
      return e;
    };
    pet.__haruDodgePatched = true;
    return true;
  }

  // ---------- 表情：事件类型 -> 表情 ----------
  var KIND_EMO = {
    gpu_hot: { emotion: 'surprised', intensity: 0.5 },
    git_commit: { emotion: 'happy', intensity: 0.8 },
    idle_long: { emotion: 'sleepy', intensity: 0.55 },
    agent_say: { emotion: 'happy', intensity: 0.6 },
    back_online: { emotion: 'joy', intensity: 1 },
    done: { emotion: 'joy', intensity: 0.9 },
    error: { emotion: 'sad', intensity: 0.7 },
    user_talk: { emotion: 'happy', intensity: 0.5 }
  };

  // ---------- 表情：agent 状态 -> 表情 ----------
  var STATE_EMO = {
    working: 'focused', thinking: 'focused', planning: 'focused', running: 'focused',
    waiting: 'neutral', waiting_approval: 'neutral', permission: 'neutral', approval: 'neutral',
    done: 'happy', complete: 'happy', completed: 'happy', finished: 'happy', success: 'happy',
    error: 'sad', failed: 'sad', failure: 'sad', fail: 'sad',
    idle: 'neutral', clear: 'neutral', reset: 'neutral', cancel: 'neutral', canceled: 'neutral'
  };

  // ---------- 补充词表（内置解析器覆盖不到的那些话）----------
  // [关键词, 参数补丁, 表情名, 动作名]
  var EXTRA = [
    [['辛苦', '累了', '疲劳', '心疼', '难受', '别太累'], { pleasure: -0.12, shyness: 0.18, focus: 0.15 }, 'sad', 'nod'],
    [['谢谢', '感谢', '厉害', '搞定', '成功', '完成', '太好了', '真棒'], { pleasure: 0.35, excitement: 0.25 }, 'happy', 'cheer'],
    [['加油', '别担心', '没事', '放心', '交给我', '我帮你', '陪你'], { pleasure: 0.2, focus: 0.3, playfulness: 0.08 }, 'focused', 'nod'],
    [['抱抱', '摸摸', '喜欢你', '想你'], { pleasure: 0.3, shyness: 0.28 }, 'shy', null],
    [['困', '想睡', '打哈欠', '没睡醒'], { sleepiness: 0.45, excitement: -0.2, playfulness: -0.15 }, 'sleepy', 'sleep'],
    [['饿', '吃点', '吃饭', '烤鱼'], { playfulness: 0.22, excitement: 0.08 }, 'playful', null],
    [['烫', '好热', '冷', '好冷'], { surprise: 0.18, focus: 0.15 }, 'surprised', null],
    [['安静', '吵'], { focus: 0.2, playfulness: -0.1 }, 'focused', null],
    [['你好', '早上好', '晚安', '哈喽'], { pleasure: 0.3, playfulness: 0.2 }, 'happy', 'wave'],
    [['再见', '拜拜', '先这样'], { pleasure: 0.15, playfulness: 0.25 }, 'happy', 'wave'],
    [['对不起', '抱歉', '我错了'], { shyness: 0.3, pleasure: -0.15 }, 'shy', 'nod'],
    [['不行', '不可以', '不要'], { anger: 0.15, focus: 0.2 }, 'angry', 'shake'],
    [['真的吗', '不会吧', '为什么', '怎么', '哪里', '什么'], { surprise: 0.2, focus: 0.25 }, 'focused', 'nod'],
    [['老大'], { pleasure: 0.2, shyness: 0.1 }, 'happy', null]
  ];

  // ---------- 短语级覆盖：单字词表会看错语境 ----------
  //
  // 页面的内建词表是「单字表」：「累」-> 犯困，于是
  // 「老大你今天是不是有点累了呀？」会被判成 sleepy（她犯困），
  // 可这句明明是在关心老大。短语优先于单字。
  // [关键词组, 参数, 表情, 动作]
  var PHRASE_EMO = [
    [['是不是有点累', '是不是很累', '你累不累', '别太累', '早点休息',
      '多注意身体', '按时吃饭', '照顾好自己'],
     { focus: 0.35, pleasure: 0.18, sleepiness: -0.35, shyness: 0.08 },
     'focused', 'nod'],
    [['我好累', '我累了', '好困', '我困了', '累死了', '我要睡了'],
     { sleepiness: 0.5, playfulness: -0.15, excitement: -0.15 },
     'sleepy', 'sleep'],
    [['对不起', '抱歉', '我错了', '怪我不小心'],
     { shyness: 0.3, pleasure: -0.15, anger: -0.1 },
     'shy', 'nod'],
    [['我爱你', '喜欢你', '想你了', '抱抱'],
     { pleasure: 0.32, shyness: 0.3, playfulness: 0.12 },
     'shy', null]
  ];

  function matchPhrase(text) {
    var t = String(text || '');
    if (!t) return null;
    for (var i = 0; i < PHRASE_EMO.length; i++) {
      var row = PHRASE_EMO[i];
      for (var j = 0; j < row[0].length; j++) {
        if (t.indexOf(row[0][j]) >= 0) {
          return { params: row[1], emotion: row[2], action: row[3] };
        }
      }
    }
    return null;
  }

  // ---------- 语气兜底：没命中情绪词时也别让脸僵着 ----------
  function toneFallback(text) {
    var t = String(text || '');
    if (!t) return null;
    var q = (t.match(/[?？]/g) || []).length;
    var ex = (t.match(/[!！]/g) || []).length;
    var ell = /\.\.\.|…/.test(t);
    var len = t.replace(/\s/g, '').length;
    // 否定词
    if (/(不|没|别|无需|不用)/.test(t) && !/(不是不)/.test(t)) {
      return { emotion: 'neutral', params: { focus: 0.25, excitement: -0.1 }, intensity: 0.5, action: null };
    }
    if (ex >= 1) {
      return { emotion: 'excited', params: { excitement: 0.45, pleasure: 0.25 }, intensity: 0.75, action: 'nod' };
    }
    if (ell) {
      return { emotion: 'sleepy', params: { sleepiness: 0.3, playfulness: -0.1 }, intensity: 0.55, action: null };
    }
    if (q >= 1) {
      return { emotion: 'focused', params: { focus: 0.35, surprise: 0.12 }, intensity: 0.65, action: 'nod' };
    }
    if (len <= 4) {
      return { emotion: 'playful', params: { playfulness: 0.3, pleasure: 0.15 }, intensity: 0.5, action: null };
    }
    // 长句陈述：轻微开心，别太夸张
    return { emotion: 'happy', params: { pleasure: 0.22, playfulness: 0.1 }, intensity: 0.45, action: null };
  }

  function matchExtra(text) {
    for (var i = 0; i < EXTRA.length; i++) {
      var row = EXTRA[i];
      for (var j = 0; j < row[0].length; j++) {
        if (text.indexOf(row[0][j]) >= 0) {
          return { params: row[1], emotion: row[2], action: row[3], word: row[0][j] };
        }
      }
    }
    return null;
  }

  // ---------- 动作冷却 ----------
  // 动作要参与表达，但不能每句都跳。
  var lastActionAt = 0;
  var ACTION_COOLDOWN = 4500;

  function playActionSoft(name) {
    if (!name) return false;
    var now = nowMs();
    if (now - lastActionAt < ACTION_COOLDOWN) return false;
    // 说话中不做大动作：会跟口型打架（跳/转圈会把嘴甩飞）
    if (speaking && (name === 'jump' || name === 'spin')) return false;
    lastActionAt = now;
    try { return window.pet.playAction(name); } catch (e) { return false; }
  }

  // ---------- 把「人设长期记忆」当情绪底色 ----------
  function personaParams() {
    if (!persona.params) return null;
    return persona.params;
  }

  // 从「性格基调」那句话里推一份情绪参数（当底色）。
  // 后端推过来的是一条条自然语言（「老大是做配音的」），这里用同一套
  // 词表翻成参数，她平时的表情就带着这份底色。
  function deriveParams(text) {
    var ex = matchExtra(String(text || ''));
    var fb = toneFallback(String(text || ''));
    var p = null;
    if (ex && ex.params) p = ex.params;
    else if (fb && fb.params) p = fb.params;
    if (!p) p = { pleasure: 0.12, playfulness: 0.08 };
    return p;
  }

  // 启动时把已经存着的长期记忆拉回来
  // （后端重启过、页面还开着的时候，就靠这一手把底色补上）
  function loadPersona() {
    try {
      fetch(BASE + '/persona-memory', { cache: 'no-store' })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) {
          if (!d || !d.items || !d.items.length) return;
          var txt = d.items.join('；');
          persona = { text: txt, params: deriveParams(txt), at: nowMs() };
        })
        .catch(function () {});
    } catch (e) {}
  }

  // ---------- 台词 -> 表情 + 动作 ----------
  function applyFromText(text) {
    var r = null;
    try { r = window.pet.parse(text, false); } catch (e) { r = null; }
    var hit = !!(r && r.matches && r.matches.length);
    var emo = null, params = null, micro = null, action = null, intensity = 0.55;

    // 短语级优先：比单字词表更懂语境（「你是不是累了」≠ 她犯困）
    var ph = matchPhrase(text);
    if (ph) {
      emo = ph.emotion;
      params = ph.params;
      action = ph.action;
      intensity = 0.68;
    } else if (hit) {
      emo = r.emotion;
      params = r.params;
      micro = r.micro;
      action = r.action;            // 内置动作词表命中：挥手/点头/摇头/跳/转圈/睡
      intensity = Math.max(0.5, r.intensity || 0.55);
    } else {
      var ex = matchExtra(text);
      if (ex) {
        emo = ex.emotion;
        params = ex.params;
        action = ex.action;
        intensity = 0.7;
      } else {
        var fb = toneFallback(text);
        if (!fb) return false;
        emo = fb.emotion;
        params = fb.params;
        action = fb.action;
        intensity = fb.intensity;
      }
    }

    // 长期人设是底色：把她「本来的性格」混进去
    var base = personaParams();
    if (base) {
      var merged = {};
      var k;
      for (k in params) if (params.hasOwnProperty(k)) merged[k] = params[k];
      for (k in base) if (base.hasOwnProperty(k)) {
        merged[k] = Math.max(merged[k] || 0, base[k] * 0.55);
      }
      params = merged;
    }

    try {
      window.pet.setEmotion({
        emotion: emo,
        intensity: intensity,
        params: params,
        micro: micro
      });
    } catch (e) { /* 角色还没建好 */ }

    if (action) playActionSoft(action);
    return true;
  }

  // ---------- SSE ----------
  function connect(path, onData) {
    var es = null;
    var lastAt = nowMs();
    function open() {
      try {
        es = new EventSource(BASE + path);
        es.onmessage = function (e) {
          lastAt = nowMs();
          try { onData(JSON.parse(e.data)); } catch (err) { /* 忽略坏包 */ }
        };
        es.onerror = function () { /* 后端没起来：EventSource 自己会重连 */ };
      } catch (err) {
        es = null;
      }
    }
    open();
    // 看门狗：EventSource 卡死时 readyState 还是 OPEN，但服务端那条连接
    // 已经写阻塞（队列塞满 -> 后端静默丢消息），页面就再也收不到台词，
    // 气泡永远停在那句旧话上（2026-12-20 真机事故）。
    // 后端每 5 秒发一条 data 心跳（ui_server.py 的 _sse），
    // 所以「20 秒一条都没来」就说明这条连接死了 -> 重建。
    setInterval(function () {
      var stale = (nowMs() - lastAt) > 20000;
      var dead = !es || es.readyState === 2;
      if (stale || dead) {
        try { if (es) es.close(); } catch (e) {}
        open();
        lastAt = nowMs();
      }
    }, 5000);
    return es;
  }

  loadPersona();

  connect('/events', function (o) {
    var text = String(o.text || '').trim();
    var kind = String(o.kind || '').trim();
    var state = String(o.state || '').trim();
    chatterSpeaking = !!(kind && CHATTER_KINDS[kind]);
    // 人设长期记忆：kind='persona' 的事件不带台词，只带性格基调
    // 「秋裤在这里！」只是后端上线提示，别拿它占气泡
    // （连接重建时会再来一次，气泡不该跟着闪）。
    if (kind === 'back_online') {
      return;
    }
    if (kind === 'persona') {
      var pd = null;
      try { pd = o.params ? JSON.parse(o.params) : null; } catch (e) { pd = null; }
      // 后端只推自然语言，没带参数就自己从这句话里推一份
      if (!pd && text) pd = deriveParams(text);
      persona = { text: text, params: pd, at: nowMs() };
      return;
    }
    var matched = false;
    if (text) {
      var chatter = !!(kind && CHATTER_KINDS[kind]);
      var prevFrag = lastFrag;
      lastFrag = text;
      // 气泡：自己管打字机，正式台词优先于闲置闲聊
      bubblePush(text, kind);
      if (!chatter) realLineAt = Date.now();
      // 表情/动作：只在「整句到齐」时算一次
      if (isWholeSentence(text, prevFrag) && text !== lastEmoText) {
        // 正式台词刚说过 -> 背景闲聊不抢表情
        if (!chatter || (Date.now() - realLineAt) >= REAL_LINE_HOLD) {
          matched = applyFromText(text);
          if (matched) lastEmoText = text;
        }
      }
    }
    if (state && STATE_EMO[state]) {
      try { window.pet.setEmotion({ emotion: STATE_EMO[state], intensity: 0.9 }); } catch (err) {}
    } else if (!matched && !text && kind && KIND_EMO[kind]) {
      // 只有「这条事件压根没有台词」才退回按事件类型走表情。
      // 有台词的时候必须让台词说了算：否则 idle_long 的兜底值是 sleepy，
      // 每来一句闲话碎片她就犯困一次，把刚按内容设好的表情冲掉。
      var k = KIND_EMO[kind];
      try { window.pet.setEmotion({ emotion: k.emotion, intensity: k.intensity }); } catch (err) {}
    }
  });

  // 口型用得到「这一帧的字」：圆唇字嘴窄，开口字嘴宽
  var ROUND_CHARS = '哦噢喔嗯呃额鹅窝我波摸佛吼';
  var OPEN_CHARS = '啊哎唉呀哈嗨';
  window.__haruMouthRound = 0;

  connect('/speak', function (o) {
    var s = String(o.state || '');
    var now = nowMs();
    if (s === 'start') {
      speaking = true;
      level = Math.max(level, 0.34);
      levelAt = now;
    } else if (s === 'frame') {
      speaking = true;
      var lv = parseFloat(o.lv || 0) || 0;
      // lv 是这一帧的 rms 量纲（实测 0.01~0.2），放大到 0~1
      var raw = Math.min(1, lv * 6.0);
      // 包络：起音快、收音慢 —— 这样嘴的开合有说话的节奏
      if (raw > level) level = level + (raw - level) * 0.65;
      else level = level + (raw - level) * 0.30;
      // 这一帧的字 -> 嘴形
      var p = String(o.p || '').trim();
      if (p) {
        // 这一帧可能带来一整簇字（实测后端是「团的」「是什么」这样一簇一簇来，
        // SpeechGate 的注释也写了：文字 token 是稀疏采样）。
        // 只看簇里最后一个字会看漏（「团的」的最后一个「的」根本不是圆唇），
        // 所以整簇扫一遍：有圆唇字就圆唇，有开口字就宽嘴，都没有就中性。
        var round = 0;
        for (var i = 0; i < p.length; i++) {
          if (ROUND_CHARS.indexOf(p.charAt(i)) >= 0) { round = 1; break; }
        }
        if (!round) {
          for (var j = 0; j < p.length; j++) {
            if (OPEN_CHARS.indexOf(p.charAt(j)) >= 0) { round = -0.6; break; }
          }
        }
        window.__haruMouthRound = Math.max(0, round);
      }
      levelAt = now;
    } else if (s === 'end') {
      speaking = false;
      level = 0;
    }
  });

  // rig 的猴补要在角色建好之后做；主脚本先跑，所以这里基本立刻可用，
  // 但保险起见没成功就每 200ms 重试一小会儿。
  var tries = 0;
  var timer = setInterval(function () {
    if ((patchRig() && dropGroundShadow() && patchDodge()) || ++tries > 50) {
      clearInterval(timer);
    }
  }, 200);

  // ---------- 每帧：气泡边界 + 眼神 ----------
  (function frame() {
    bubbleKeepInView();
    // 兜底：打字机卡住（异常）时别让气泡永远挂着
    if (bubbleTimer && bubbleLastTypeAt && nowMs() - bubbleLastTypeAt > 30000) {
      clearInterval(bubbleTimer);
      bubbleTimer = null;
      bubbleScheduleHide();
    }
    // 硬兜底：过了截止时间还亮着 -> 强制灭掉（不管定时器还在不在）
    if (bubbleDeadline && nowMs() > bubbleDeadline) {
      bubbleDeadline = 0;
      if (bubbleTimer) { clearInterval(bubbleTimer); bubbleTimer = null; }
      if (bubbleHideTimer) { clearTimeout(bubbleHideTimer); bubbleHideTimer = null; }
      var bEl = bubbleGet();
      if (bEl) { bEl.classList.remove('show'); bEl.textContent = ''; }
    }
    // 眼神：说话时面朝前；不说话时优先用桌面壳推来的鼠标位置
    var emo = window.pet && window.pet._debug && window.pet._debug.emo;
    if (emo) {
      var now = nowMs();
      if (speaking) {
        // 面朝前，带一点点呼吸式的微动，别死盯
        try {
          emo.set({ gaze: [(Math.random() - 0.5) * 0.06, (Math.random() - 0.5) * 0.04],
                    gazeHold: GazeHold });
        } catch (e) {}
      } else if (gaze && (now - gazeAt) < 3000) {
        try {
          emo.set({ gaze: [gaze.x, gaze.y], gazeHold: GazeHold });
        } catch (e) {}
      }
    }
    requestAnimationFrame(frame);
  })();

  window.__haruBridge = {
    base: BASE,
    say: function (t) { try { return window.pet.say(t); } catch (e) { return null; } },
    emotion: function (e, i) { try { return window.pet.setEmotion({ emotion: e, intensity: i || 1 }); } catch (x) { return null; } },
    action: function (a) { try { return window.pet.playAction(a); } catch (x) { return false; } },
    state: function () { try { return window.pet.getState(); } catch (x) { return null; } },
    // 桌面壳调用：推入全屏鼠标换算出来的朝向
    setGaze: function (x, y) {
      gaze = { x: Math.max(-1, Math.min(1, x)), y: Math.max(-1, Math.min(1, y)) };
      gazeAt = nowMs();
    },
    clearGaze: function () { gaze = null; gazeAt = 0; },
    // 桌面壳调用：人设长期记忆（性格基调）
    setPersona: function (text, params) {
      persona = { text: String(text || ''), params: params || null, at: nowMs() };
    },
    // 桌面壳调用：被戳了一下 -> 随机反应（害羞 / 假装生气 / 闪躲 …）
    //
    // 台词必须走 bubblePush（桥接层自己的打字机）：
    // 页面自带的 pet.say() / setEmotion({speech}) 都会 clearInterval 从头重打，
    // 后端正式台词是分片流式来的，两套一起写同一个气泡会互相冲掉。
    // 她正在说话的时候也不抢气泡 —— 正式台词优先。
    poke: function (spec) {
      spec = spec || {};
      var out = { ok: false, spoke: false, emotion: spec.emotion || '' };
      try {
        if (spec.emotion) {
          window.pet.setEmotion({
            emotion: spec.emotion,
            intensity: spec.intensity || 0.85,
            params: spec.params || null,
            micro: spec.micro || null
          });
        }
        if (spec.action) {
          try { window.pet.playAction(spec.action); } catch (e) {}
        }
        // 接下来几秒不让闲置闲聊把她的表情和气泡冲掉
        // （戳她的反应也算一句正经话）。
        realLineAt = Date.now();
        var line = String(spec.line || '');
        // 她在**回话**的时候不抢气泡（正式台词优先）；
        // 但她只是在**自己嘀咕**的话，戳她照样要出反应。
        if (line && (!speaking || chatterSpeaking)) {
          bubblePush(line, 'poke');
          out.spoke = true;
        }
        out.ok = true;
      } catch (e) {}
      return out;
    }
  };
})();
