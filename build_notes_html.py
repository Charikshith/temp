"""Render notes.md into a self-contained, designed notes.html.

Reads notes.md at build time and embeds it. The ```mermaid``` fences in
notes.md (kept for GitHub's native Markdown rendering) are replaced here with
bespoke HTML/CSS diagrams so the web page is spacious and on-theme instead of
relying on Mermaid's cramped auto-layout. The page supports light/dark themes
(follows the OS preference, with a remembered manual toggle). Re-run after
editing notes.md:

    python build_notes_html.py
"""

import re
from pathlib import Path

HERE = Path(__file__).parent
DOCS = HERE / "docs"
SRC = DOCS / "notes.md"
OUT = DOCS / "notes.html"
TITLE = "Build Your Own Claude"

# --- bespoke HTML diagrams, in the same order the mermaid blocks appear ------
# (1 roadmap, 2 architecture, 3 agent loop, 4 dispatch). No blank lines inside
# each block, so marked.js passes them through verbatim as raw HTML.
DIAGRAMS = [
"""<div class="hdiagram roadmap">
<div class="step done"><span class="num">1</span><span class="lbl">Chat</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">2</span><span class="lbl">Advertise tool</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">3</span><span class="lbl">Execute + loop</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">4</span><span class="lbl">Multi-tool explore</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">5</span><span class="lbl">write_file + safety</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">6</span><span class="lbl">bash</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">7</span><span class="lbl">Interactive REPL</span></div>
<div class="arrow">&rarr;</div>
<div class="step done"><span class="num">8</span><span class="lbl">Modularize + CLI</span></div>
</div>""",
"""<div class="hdiagram flow">
<div class="node accent">User prompt</div>
<div class="conn">&#9660;</div>
<div class="row2"><div class="node ghost">config.py<small>.env &rarr; Config</small></div><span class="to">&rarr;</span><div class="node">main.py<small>agent loop</small></div></div>
<div class="conn">&#9660; messages + tools&nbsp;&nbsp;&middot;&nbsp;&nbsp;&#9650; stream of text / tool_calls</div>
<div class="node">llm_client.py<small>chat_stream &#8644; OpenAI-compatible endpoint</small></div>
<div class="conn">&#9660; tool name + args</div>
<div class="node decision">TOOLS dispatch</div>
<div class="fan"><div class="chip">read_file</div><div class="chip">read_directory</div><div class="chip">glob</div><div class="chip">grep</div></div>
<div class="conn">&#9660; result &rarr; back into the loop &rarr; final answer</div>
</div>""",
"""<div class="hdiagram loop">
<div class="node">Build messages<small>system + user</small></div>
<div class="conn">&#9660;</div>
<div class="node accent">Stream reply<small>collect text + tool_calls</small></div>
<div class="conn">&#9660;</div>
<div class="node decision">Any tool_calls?</div>
<div class="branches"><div class="branch"><span class="blabel no">NO</span><div class="node stop">Save answer &rarr; STOP</div></div><div class="branch"><span class="blabel yes">YES</span><div class="node">For each call<small>1&nbsp;&middot; append request&nbsp;&nbsp; 2&nbsp;&middot; run tool&nbsp;&nbsp; 3&nbsp;&middot; append result</small></div></div></div>
<div class="loopback">&#8634; loop back &mdash; results now in context</div>
</div>""",
"""<div class="hdiagram pipeline">
<div class="node">tool_call<small>name = 'grep'&nbsp;&middot; args = (pattern&hellip;)</small></div>
<div class="arrow">&rarr;</div>
<div class="node">fn = TOOLS.get(name)</div>
<div class="arrow">&rarr;</div>
<div class="node accent">grep()</div>
<div class="arrow">&rarr;</div>
<div class="node">fn(**args)</div>
<div class="arrow">&rarr;</div>
<div class="node">result string</div>
<div class="arrow">&rarr;</div>
<div class="node">role: tool message</div>
</div>""",
]

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — Learning Journal</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&family=Hanken+Grotesk:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<link id="hl-dark" rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
<link id="hl-light" rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github.min.css" disabled>
<style>
:root,:root[data-theme="dark"]{
  --bg:#0b0f15; --bg-soft:#0e131b; --panel:#131a23; --panel-2:#0e141c;
  --border:#222c38; --border-soft:#1a222d;
  --fg:#e8eef4; --fg-soft:#b3bfca; --muted:#7c8a98;
  --clay:#d97757; --clay-bright:#ec8e6f; --teal:#5ec8b6; --green:#57c98a; --amber:#e0a64a; --red:#ef9a8a;
  --node-bg:#161d27; --th-bg:#10161e; --code-bg:#1a222d; --code-fg:#f0c8b6; --pre-fg:#cdd6e0;
  --diagram-bg:radial-gradient(120% 120% at 50% 0%,#10171f,#0b1016);
  --banner-bg:radial-gradient(820px 380px at 12% -25%,rgba(217,119,87,.22),transparent 60%),radial-gradient(700px 480px at 96% 8%,rgba(94,200,182,.13),transparent 55%),linear-gradient(180deg,#0d131b,#0a0e14);
  --title-grad:linear-gradient(120deg,#fff 20%,#f3d9cd 60%,var(--clay-bright));
  --dot-grid:rgba(255,255,255,.05); --hover:rgba(255,255,255,.018); --chip-bg:rgba(255,255,255,.02);
  --grain:.022;
}
:root[data-theme="light"]{
  --bg:#faf8f5; --bg-soft:#f2ede7; --panel:#fffdfb; --panel-2:#f5f0ea;
  --border:#e4ddd3; --border-soft:#ece6dd;
  --fg:#2a2520; --fg-soft:#574f47; --muted:#8a8074;
  --clay:#c0532f; --clay-bright:#a8472a; --teal:#15897a; --green:#2c9760; --amber:#9c7416; --red:#bf432b;
  --node-bg:#fffdfb; --th-bg:#f3ede5; --code-bg:#f3ece3; --code-fg:#a8472a; --pre-fg:#2f2a25;
  --diagram-bg:radial-gradient(120% 120% at 50% 0%,#fffdfb,#f3ece4);
  --banner-bg:radial-gradient(820px 380px at 12% -25%,rgba(192,83,47,.16),transparent 60%),radial-gradient(700px 480px at 96% 8%,rgba(21,137,122,.14),transparent 55%),linear-gradient(180deg,#fbf6f0,#f3ebe1);
  --title-grad:linear-gradient(120deg,#3a2a22 10%,#9e4a2c 55%,var(--clay));
  --dot-grid:rgba(0,0,0,.06); --hover:rgba(0,0,0,.022); --chip-bg:rgba(0,0,0,.02);
  --grain:.03;
}
*{ box-sizing:border-box; }
html{ scroll-behavior:smooth; scroll-padding-top:24px; }
body{ margin:0; background:var(--bg); color:var(--fg); font-family:var(--body);
  line-height:1.7; font-size:16.5px; -webkit-font-smoothing:antialiased;
  --display:"Bricolage Grotesque",Georgia,serif;
  --body:"Hanken Grotesk",-apple-system,BlinkMacSystemFont,sans-serif;
  --mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
body{ font-family:var(--body); }
body::before{ content:""; position:fixed; inset:0; z-index:9999; pointer-events:none; opacity:var(--grain);
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='2'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E"); }
::selection{ background:rgba(217,119,87,.3); }
::-webkit-scrollbar{ width:11px; height:11px; }
::-webkit-scrollbar-thumb{ background:var(--border); border-radius:7px; border:2px solid var(--bg); }
::-webkit-scrollbar-track{ background:var(--bg); }

#progress{ position:fixed; top:0; left:0; height:3px; width:0; z-index:10000;
  background:linear-gradient(90deg,var(--clay),var(--amber),var(--teal)); transition:width .08s linear; }

#theme-toggle{ position:fixed; top:15px; right:18px; z-index:10001; width:40px; height:40px; border-radius:50%;
  border:1px solid var(--border); background:var(--panel); color:var(--fg); font-size:17px; cursor:pointer;
  display:flex; align-items:center; justify-content:center; transition:.2s; box-shadow:0 8px 22px -12px rgba(0,0,0,.5); }
#theme-toggle:hover{ border-color:var(--clay); color:var(--clay-bright); transform:translateY(-1px); }

.banner{ position:relative; overflow:hidden; padding:74px 28px 60px; border-bottom:1px solid var(--border);
  background:var(--banner-bg); }
.banner::after{ content:""; position:absolute; inset:0; pointer-events:none; opacity:.5;
  background-image:radial-gradient(var(--dot-grid) 1px, transparent 1px); background-size:24px 24px;
  -webkit-mask:linear-gradient(180deg,#000,transparent 78%); mask:linear-gradient(180deg,#000,transparent 78%); }
.banner-inner{ position:relative; max-width:1180px; margin:0 auto; }
.eyebrow{ font-family:var(--mono); font-size:12px; letter-spacing:.16em; text-transform:uppercase;
  color:var(--clay-bright); display:flex; align-items:center; gap:9px; }
.eyebrow .dot{ width:7px; height:7px; border-radius:50%; background:var(--clay);
  box-shadow:0 0 0 4px rgba(217,119,87,.18); animation:pulse 2.6s ease-in-out infinite; }
@keyframes pulse{ 50%{ box-shadow:0 0 0 8px rgba(217,119,87,0); } }
.banner h1{ font-family:var(--display); font-weight:700; font-size:clamp(40px,7vw,76px); line-height:.98;
  margin:.34em 0 .12em; letter-spacing:-.02em;
  background:var(--title-grad); -webkit-background-clip:text; background-clip:text; color:transparent; }
.banner .tagline{ font-size:clamp(16px,2.4vw,20px); color:var(--fg-soft); max-width:60ch; margin:0 0 26px; }
.meta{ display:flex; flex-wrap:wrap; gap:9px; }
.meta span{ font-family:var(--mono); font-size:12px; color:var(--fg-soft); padding:5px 12px;
  border:1px solid var(--border); border-radius:999px; background:var(--chip-bg); }
.meta span::before{ content:"\25B9 "; color:var(--teal); }

.wrap{ display:flex; gap:46px; max-width:1180px; margin:0 auto; padding:44px 28px 90px; align-items:flex-start; }
nav#toc{ position:sticky; top:24px; flex:0 0 246px; font-size:13.5px; max-height:calc(100vh - 48px); overflow:auto; }
nav#toc .toc-head{ font-family:var(--mono); font-size:11px; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted); margin-bottom:12px; padding-left:13px; }
nav#toc ul{ list-style:none; margin:0; padding:0; }
nav#toc .toc-h2{ display:flex; align-items:center; gap:8px; width:100%; text-align:left; cursor:pointer;
  background:none; border:none; border-left:2px solid var(--border-soft); color:var(--fg-soft);
  font-family:var(--body); font-size:13.5px; line-height:1.35; padding:6px 6px 6px 11px; transition:.18s; }
nav#toc .toc-h2:hover{ color:var(--fg); border-left-color:var(--clay); }
nav#toc .toc-h2.active,nav#toc .toc-h2.current{ color:var(--clay-bright); border-left-color:var(--clay); background:var(--chip-bg); }
nav#toc .toc-h2 .caret{ flex:0 0 9px; font-size:9px; color:var(--muted); transition:transform .2s; }
nav#toc .toc-group.open .toc-h2 .caret{ transform:rotate(90deg); }
nav#toc .toc-group.no-subs .caret{ visibility:hidden; }
nav#toc .toc-h2 .lbl{ flex:1; }
nav#toc .toc-subs{ overflow:hidden; max-height:0; transition:max-height .3s ease; }
nav#toc .toc-group.open .toc-subs{ max-height:1200px; }
nav#toc .toc-subs a{ display:block; text-decoration:none; color:var(--muted); font-size:12.5px; line-height:1.3;
  padding:4px 0 4px 28px; border-left:2px solid var(--border-soft); transition:.15s; }
nav#toc .toc-subs a:hover{ color:var(--fg-soft); border-left-color:var(--clay); }
nav#toc .toc-subs a.active{ color:var(--clay-bright); border-left-color:var(--clay); }
main{ flex:1 1 auto; min-width:0; max-width:850px; }

main h1,main h2,main h3,main h4{ font-family:var(--display); font-weight:600; line-height:1.22;
  margin:1.9em 0 .55em; letter-spacing:-.01em; color:var(--fg); }
main h2{ font-size:30px; padding-bottom:.34em; border-bottom:1px solid var(--border);
  display:flex; align-items:baseline; gap:.5ch; }
main h2::before{ content:"\00A7"; color:var(--clay); font-size:.7em; font-weight:700; }
main h3{ font-size:21px; }
main h4{ font-size:17px; color:var(--fg); font-family:var(--body); font-weight:700; }
main h2:first-child,main h3:first-child{ margin-top:0; }
main p,main li{ color:var(--fg-soft); }
main strong{ color:var(--fg); font-weight:700; }
a{ color:var(--clay-bright); text-decoration:none; border-bottom:1px solid rgba(192,83,47,.3); }
a:hover{ border-bottom-color:var(--clay-bright); }
hr{ border:none; height:1px; background:linear-gradient(90deg,transparent,var(--border),transparent); margin:3em 0; }

code{ font-family:var(--mono); font-size:.84em; background:var(--code-bg); color:var(--code-fg);
  padding:.16em .42em; border-radius:6px; border:1px solid var(--border-soft); }
pre{ background:var(--panel-2); border:1px solid var(--border); border-radius:12px; padding:18px 20px;
  overflow:auto; margin:1.4em 0; box-shadow:0 18px 40px -30px rgba(0,0,0,.4); }
pre code{ background:none; border:none; padding:0; color:var(--pre-fg); font-size:13.5px; line-height:1.62; }
pre code.hljs{ background:none; }
main img{ max-width:100%; height:auto; display:block; margin:1.2em auto; border-radius:12px;
  border:1px solid var(--border); box-shadow:0 22px 48px -30px rgba(0,0,0,.6); }

blockquote{ margin:1.5em 0; padding:16px 20px; border:1px solid var(--border); border-left:3px solid var(--clay);
  border-radius:0 12px 12px 0; background:linear-gradient(90deg,rgba(217,119,87,.07),rgba(217,119,87,0) 60%); }
blockquote p{ margin:.35em 0; color:var(--fg-soft); }
blockquote p:first-child{ margin-top:0; } blockquote p:last-child{ margin-bottom:0; }

table{ border-collapse:collapse; width:100%; margin:1.5em 0; font-size:14.5px;
  border:1px solid var(--border); border-radius:10px; overflow:hidden; }
th,td{ border-bottom:1px solid var(--border-soft); padding:10px 14px; text-align:left; }
th{ background:var(--th-bg); font-family:var(--mono); font-size:12px; letter-spacing:.04em; text-transform:uppercase; color:var(--fg); }
tr:last-child td{ border-bottom:none; }
tbody tr:hover{ background:var(--hover); }

main ul,main ol{ padding-left:1.4em; }
main li{ margin:.3em 0; }
li.task-list-item{ list-style:none; margin-left:-1.1em; }
li.task-list-item input{ appearance:none; -webkit-appearance:none; width:15px; height:15px; border:1.5px solid var(--border);
  border-radius:4px; vertical-align:-2px; margin-right:8px; position:relative; background:var(--panel-2); }
li.task-list-item input:checked{ background:var(--green); border-color:var(--green); }
li.task-list-item input:checked::after{ content:"\2713"; position:absolute; inset:0; color:#06140c; font-size:11px;
  display:flex; align-items:center; justify-content:center; font-weight:800; }

/* ---------- bespoke HTML diagrams ---------- */
.hdiagram{ background:var(--diagram-bg); border:1px solid var(--border);
  border-radius:16px; padding:34px 28px; margin:1.9em 0; overflow-x:auto;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.03), 0 24px 50px -34px rgba(0,0,0,.5); }
.hdiagram::before{ content:"diagram"; display:block; font-family:var(--mono); font-size:10px; letter-spacing:.18em;
  text-transform:uppercase; color:var(--muted); margin-bottom:22px; }
.hdiagram .node{ font-family:var(--mono); font-size:13px; color:var(--fg); background:var(--node-bg);
  border:1px solid var(--border); border-radius:11px; padding:13px 17px; line-height:1.45; text-align:center;
  display:inline-flex; flex-direction:column; gap:3px; }
.hdiagram .node small{ font-family:var(--body); font-size:11.5px; color:var(--muted); }
.hdiagram .node.accent{ border-color:var(--clay); color:var(--clay-bright);
  background:linear-gradient(180deg,rgba(217,119,87,.16),rgba(217,119,87,.05)); }
.hdiagram .node.accent small{ color:var(--clay-bright); }
.hdiagram .node.ghost{ border-style:dashed; color:var(--fg-soft); background:transparent; }
.hdiagram .node.decision{ border-color:var(--amber); border-radius:999px; color:var(--amber); font-weight:600;
  background:linear-gradient(180deg,rgba(224,166,74,.14),rgba(224,166,74,.04)); }
.hdiagram .node.stop{ border-color:var(--green); color:var(--green);
  background:linear-gradient(180deg,rgba(87,201,138,.14),rgba(87,201,138,.04)); }
.hdiagram .arrow{ font-family:var(--mono); color:var(--muted); font-size:18px; }
.hdiagram .to{ font-family:var(--mono); color:var(--clay); font-size:18px; align-self:center; }
.hdiagram .conn{ display:block; text-align:center; color:var(--muted); font-family:var(--mono); font-size:12px; margin:13px 0; }
.hdiagram .chip{ font-family:var(--mono); font-size:12.5px; color:var(--teal); border:1px solid rgba(94,200,182,.4);
  background:rgba(94,200,182,.07); border-radius:999px; padding:8px 15px; }
.hdiagram.roadmap,.hdiagram.pipeline{ display:flex; align-items:center; gap:14px; flex-wrap:wrap; justify-content:center; }
.hdiagram.roadmap .step{ display:flex; flex-direction:column; align-items:center; gap:7px; min-width:108px;
  padding:15px 13px; border:1px solid var(--border); border-radius:13px; background:var(--node-bg); }
.hdiagram.roadmap .step .num{ font-family:var(--mono); width:31px; height:31px; display:flex; align-items:center;
  justify-content:center; border-radius:50%; border:1px solid var(--border); font-size:13px; }
.hdiagram.roadmap .step .lbl{ font-size:12.5px; color:var(--fg-soft); text-align:center; }
.hdiagram.roadmap .step.done{ border-color:rgba(87,201,138,.45); }
.hdiagram.roadmap .step.done .num{ background:var(--green); color:#06140c; border-color:var(--green); font-weight:800; }
.hdiagram.roadmap .step.next{ border-color:var(--amber); box-shadow:0 0 0 3px rgba(224,166,74,.14); }
.hdiagram.roadmap .step.next .num{ background:var(--amber); color:#1c1402; border-color:var(--amber); font-weight:800; }
.hdiagram.roadmap .step.todo{ opacity:.55; }
.hdiagram.flow,.hdiagram.loop{ display:flex; flex-direction:column; align-items:center; }
.hdiagram.flow .row2{ display:flex; align-items:center; gap:14px; flex-wrap:wrap; justify-content:center; }
.hdiagram.flow .fan{ display:flex; gap:12px; flex-wrap:wrap; justify-content:center; margin-top:4px; }
.hdiagram.loop .branches{ display:flex; gap:26px; flex-wrap:wrap; justify-content:center; margin-top:14px; align-items:flex-start; }
.hdiagram.loop .branch{ display:flex; flex-direction:column; align-items:center; gap:9px; max-width:320px; }
.hdiagram .blabel{ font-family:var(--mono); font-size:11px; letter-spacing:.1em; padding:3px 11px; border-radius:999px; }
.hdiagram .blabel.no{ color:var(--red); border:1px solid rgba(239,154,138,.4); }
.hdiagram .blabel.yes{ color:var(--green); border:1px solid rgba(87,201,138,.4); }
.hdiagram .loopback{ margin-top:18px; font-family:var(--mono); font-size:12px; color:var(--clay);
  border:1px dashed rgba(217,119,87,.5); border-radius:999px; padding:8px 17px; }

footer{ max-width:1180px; margin:0 auto; padding:30px 28px 70px; color:var(--muted); font-size:13px;
  font-family:var(--mono); border-top:1px solid var(--border-soft); }
footer code{ font-size:12px; }

@keyframes fadeUp{ from{ opacity:0; transform:translateY(16px);} to{ opacity:1; transform:none;} }
.banner-inner>*{ opacity:0; animation:fadeUp .75s cubic-bezier(.2,.7,.2,1) forwards; }
.eyebrow{ animation-delay:.02s; } .banner h1{ animation-delay:.10s; }
.banner .tagline{ animation-delay:.20s; } .meta{ animation-delay:.30s; }
main,nav#toc{ animation:fadeUp .8s ease .26s both; }
@media (prefers-reduced-motion:reduce){ *{ animation:none!important; transition:none!important; } html{ scroll-behavior:auto; } }
@media (max-width:1000px){ nav#toc{ display:none; } .wrap{ padding:30px 20px 70px; } .banner{ padding:54px 20px 44px; } }
</style>
<script>
  (function () {
    var t = localStorage.getItem('theme') ||
      ((window.matchMedia && matchMedia('(prefers-color-scheme: light)').matches) ? 'light' : 'dark');
    document.documentElement.setAttribute('data-theme', t);
    var l = document.getElementById('hl-light'), d = document.getElementById('hl-dark');
    if (l) l.disabled = (t !== 'light');
    if (d) d.disabled = (t === 'light');
  })();
</script>
</head>
<body>
<div id="progress"></div>
<button id="theme-toggle" type="button" aria-label="Toggle light / dark theme">&#9728;</button>

<header class="banner">
  <div class="banner-inner">
    <div class="eyebrow"><span class="dot"></span>build-your-own coding agent</div>
    <h1>__TITLE__</h1>
    <p class="tagline">From a plain chat call to a tool-using agent loop — typed by hand, one stage at a time.</p>
    <div class="meta"><span>OpenAI-compatible API</span><span>streaming</span><span>tool-calling</span><span>agent loop</span></div>
  </div>
</header>

<div class="wrap">
  <nav id="toc"><div class="toc-head">Contents</div></nav>
  <main id="content">Loading…</main>
</div>

<footer>Generated from <code>notes.md</code> · refresh with <code>python build_notes_html.py</code></footer>

<script type="text/markdown" id="md">
__MARKDOWN__
</script>

<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<script>
(function () {
  var source = document.getElementById('md').textContent;
  var main = document.getElementById('content');
  main.innerHTML = marked.parse(source);

  main.querySelectorAll('pre code[class*="language-"]').forEach(function (code) {
    hljs.highlightElement(code);
  });

  // Collapsible table of contents: main headings expand to reveal sub-headings.
  var toc = document.getElementById('toc');
  var listEl = document.createElement('ul');
  toc.appendChild(listEl);
  var map = {}, groups = [], cur = null, i = 0;

  main.querySelectorAll('h2, h3').forEach(function (h) {
    if (!h.id) h.id = 'sec-' + (i++);
    if (h.tagName === 'H2') {
      var li = document.createElement('li'); li.className = 'toc-group';
      var btn = document.createElement('button'); btn.type = 'button'; btn.className = 'toc-h2';
      btn.setAttribute('aria-expanded', 'false'); btn.dataset.target = h.id;
      var caret = document.createElement('span'); caret.className = 'caret'; caret.innerHTML = '&#9656;';
      var lbl = document.createElement('span'); lbl.className = 'lbl'; lbl.textContent = h.textContent;
      btn.appendChild(caret); btn.appendChild(lbl);
      var subs = document.createElement('ul'); subs.className = 'toc-subs';
      li.appendChild(btn); li.appendChild(subs); listEl.appendChild(li);
      groups.push(li);
      map[h.id] = { kind: 'h2', btn: btn, group: li };
      cur = { subs: subs, btn: btn, group: li };
    } else if (cur) {
      var a = document.createElement('a'); a.href = '#' + h.id; a.textContent = h.textContent;
      cur.subs.appendChild(a);
      map[h.id] = { kind: 'h3', link: a, group: cur.group, h2btn: cur.btn };
    }
  });
  groups.forEach(function (g) { if (!g.querySelector('.toc-subs a')) g.classList.add('no-subs'); });

  function openOnly(group) {
    groups.forEach(function (g) {
      var on = (g === group);
      g.classList.toggle('open', on);
      var b = g.querySelector('.toc-h2'); if (b) b.setAttribute('aria-expanded', on ? 'true' : 'false');
    });
  }

  listEl.querySelectorAll('.toc-h2').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var li = btn.parentElement;
      if (!li.classList.contains('no-subs')) openOnly(li.classList.contains('open') ? null : li);
      var t = document.getElementById(btn.dataset.target);
      if (t) t.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });

  // Scrollspy: highlight + auto-open the section currently in view.
  var spy = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (!e.isIntersecting) return;
      var info = map[e.target.id]; if (!info) return;
      listEl.querySelectorAll('.active,.current').forEach(function (x) { x.classList.remove('active', 'current'); });
      if (info.kind === 'h2') { info.btn.classList.add('active'); openOnly(info.group); }
      else { info.link.classList.add('active'); info.h2btn.classList.add('current'); openOnly(info.group); }
    });
  }, { rootMargin: '0px 0px -72% 0px', threshold: 0 });
  main.querySelectorAll('h2, h3').forEach(function (h) { spy.observe(h); });

  // Reading-progress bar.
  var bar = document.getElementById('progress');
  window.addEventListener('scroll', function () {
    var d = document.documentElement;
    bar.style.width = (d.scrollTop / (d.scrollHeight - d.clientHeight) * 100) + '%';
  }, { passive: true });

  // Theme toggle.
  var root = document.documentElement, btn = document.getElementById('theme-toggle');
  function glyph(t) { btn.innerHTML = (t === 'light') ? '&#9790;' : '&#9728;'; }  // moon / sun
  glyph(root.getAttribute('data-theme'));
  btn.addEventListener('click', function () {
    var next = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    root.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);
    document.getElementById('hl-light').disabled = (next !== 'light');
    document.getElementById('hl-dark').disabled = (next === 'light');
    glyph(next);
  });
})();
</script>
</body>
</html>
"""


def main() -> None:
    md = SRC.read_text(encoding="utf-8")

    # Drop the leading H1 — the hero banner already shows the title.
    lines = md.split("\n")
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
        while lines and lines[0].strip() == "":
            lines = lines[1:]
        md = "\n".join(lines)

    # Replace each ```mermaid``` block (in order) with a bespoke HTML diagram.
    counter = {"i": 0}

    def repl(_m):
        i = counter["i"]
        counter["i"] += 1
        return DIAGRAMS[i] if i < len(DIAGRAMS) else _m.group(0)

    md = re.sub(r"```mermaid\r?\n.*?\r?\n```", repl, md, flags=re.DOTALL)
    if counter["i"] != len(DIAGRAMS):
        print(f"WARNING: found {counter['i']} mermaid blocks but have {len(DIAGRAMS)} HTML diagrams")

    # Guard: embedded markdown must not contain a literal closing script tag.
    md = md.replace("</script>", "<\\/script>")

    html = TEMPLATE.replace("__TITLE__", TITLE).replace("__MARKDOWN__", md)
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT} ({len(html):,} bytes), replaced {counter['i']} diagrams")


if __name__ == "__main__":
    main()
