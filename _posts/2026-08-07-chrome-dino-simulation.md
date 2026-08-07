---
layout: post
comments: false
title: "Teaching the Chrome Dino to Play itself"
excerpt: "How does a machine learn a game when nobody teaches it the rules?"
date:   2026-08-07 00:00:00
mathjax: false
tags:
  - dqn
  - simulation
  - reinforcement learning
---

<!-- Atlas: Reinforcement learning · Model training · Traditional ML evaluation -->

### Question
##### How does a machine learn a game when nobody teaches it the rules?

<p align="center">
  <img src="/assets/breakout-go.png" loading="lazy" decoding="async">
</p>

> A few weeks ago, I rewatched the DeepMind documentary about [AlphaGo](https://www.alphagomovie.com/). It follows the AI system that beat the world's best player at Go, a game long thought too intuitive for machines. Before they created AlphaGo, they built a prototype to prove the concept. an Agent learning to play Atari Breakout from nothing but the raw screen and the score. No rules, no strategy, no idea what the paddle was for. Left running for a long period, it found a tunnelling trick its own creators had not thought of. I found this interesting and thought about building something similar to understand how it works. 

<p align="center">
  <img src="/assets/chrome-dino-hero.avif" loading="lazy" decoding="async">
</p>

> A few days ago my internet dropped and Chrome offered me its small offline [dinosaur](https://en.wikipedia.org/wiki/Dinosaur_Game) to pass the time. I played it longer than I should admit. I got the idea that it might be similar to Breakout. One agent, one tiny world, three things it can do, and a score that only climbs if it survives. A clean agent and environment loop, simple enough to build from scratch and watch learn. So I rebuilt the Chrome dino game and used a reinforcement learning approach to help it play, in the browser. The point was to understand it through implementation, one piece at a time.

### Data

> In conventional supervised learning the data is the starting point. You get a dataset, and the goal is to train a model to fit it: to find a predictable pattern within the data itself. Reinforcement learning does not work that way. There is no dataset. The agent generates its own as it plays, and that data changes every time the agent changes.

> The data can be thought of as a flow of moments. Each moment captures four things: the state the dino was in, the action it took, the reward it received, and the state that followed.

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Press+Start+2P&display=swap" rel="stylesheet">
<style>
  .rl-wrap{
    --paper:#ffffff; --paper2:#f6f7f8; --line:#dadce0;
    --ink:#535353; --ink2:#9aa0a6; --text:#3c4043;
    --blue:#1a73e8; --blue-dim:rgba(26,115,232,.16); --red:#d93025;
    --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    --mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    --pixel:"Press Start 2P",var(--mono);

    box-sizing:border-box;
    max-width:640px;
    margin:0 auto;
    padding:16px 16px 12px;
    background:var(--paper);
    border:1px solid var(--line);
    border-radius:12px;
    font-family:var(--sans);
    color:var(--text);
  }
  .rl-wrap *{ box-sizing:border-box; }

  .rl-wrap .rl-cap-top{ text-align:center; margin:2px 0 10px; }
  .rl-wrap .rl-pixel{ font-family:var(--pixel); font-size:12px; line-height:1.5; letter-spacing:.5px; color:var(--text); }
  .rl-wrap .rl-sub{ margin-top:8px; font-size:12px; color:var(--ink2); letter-spacing:.2px; }

  .rl-wrap .rl-svg{ display:block; width:100%; height:auto; }

  .rl-wrap .rl-cap-bot{ margin:10px 4px 2px; font-size:12.5px; line-height:1.55; color:var(--ink); text-align:center; }
  .rl-wrap .rl-cap-bot b{ color:var(--blue); font-weight:600; }

  /* nodes */
  .rl-wrap .node .halo{ fill:var(--blue-dim); opacity:0; transition:opacity .38s ease; }
  .rl-wrap .node .box{ fill:var(--paper); stroke:var(--line); stroke-width:1; transition:stroke .38s ease, stroke-width .38s ease; }
  .rl-wrap .node .title{ font-family:var(--mono); font-weight:700; font-size:15px; letter-spacing:1.2px; fill:var(--text); text-anchor:middle; transition:fill .38s ease; }
  .rl-wrap .node .sub{ font-family:var(--mono); font-weight:400; font-size:9px; letter-spacing:.3px; fill:var(--ink2); text-anchor:middle; }
  .rl-wrap .node .neg{ fill:var(--red); }
  .rl-wrap .node.on .box{ stroke:var(--blue); stroke-width:2; }
  .rl-wrap .node.on .title{ fill:var(--blue); }
  .rl-wrap .node.on .halo{ opacity:1; }

  /* arrows */
  .rl-wrap .arrow .ln{ fill:none; stroke:var(--ink2); stroke-width:2; transition:stroke .38s ease, stroke-width .38s ease; }
  .rl-wrap .arrow .head{ fill:var(--ink2); transition:fill .38s ease; }
  .rl-wrap .arrow.on .ln{ stroke:var(--blue); stroke-width:2.4; stroke-dasharray:6 7; animation:rl-flow .8s linear infinite; }
  .rl-wrap .arrow.on .head{ fill:var(--blue); }

  /* closing arrow: distinct even at rest */
  .rl-wrap .arrow.closing .ln{ stroke:var(--ink); stroke-width:3; }
  .rl-wrap .arrow.closing .head{ fill:var(--ink); }
  .rl-wrap .arrow.closing.on .ln{ stroke:var(--blue); stroke-width:3.4; }
  .rl-wrap .arrow.closing.on .head{ fill:var(--blue); }

  .rl-wrap .chip .pill{ fill:var(--paper); stroke:var(--ink2); stroke-width:1; transition:stroke .38s ease; }
  .rl-wrap .chip .lbl{ font-family:var(--mono); font-weight:400; font-size:8px; letter-spacing:.4px; fill:var(--ink); text-anchor:middle; transition:fill .38s ease; }
  .rl-wrap .arrow.closing.on .pill{ stroke:var(--blue); }
  .rl-wrap .arrow.closing.on .lbl{ fill:var(--blue); }

  /* dino in the centre */
  .rl-wrap #rl-dino-px rect{ fill:var(--ink); }
  .rl-wrap .rl-dino-hole{ fill:var(--paper); }
  .rl-wrap .rl-ground{ stroke:var(--line); stroke-width:2; stroke-linecap:round; }

  @keyframes rl-flow{ to{ stroke-dashoffset:-13; } }

  @media (prefers-reduced-motion: reduce){
    .rl-wrap .arrow .ln, .rl-wrap .arrow.on .ln{ animation:none !important; stroke-dasharray:none !important; }
  }
</style>

<div id="rl-moment" class="rl-wrap" role="img"
     aria-label="A four-step reinforcement-learning loop with the Chrome dino at its centre: state, then action, then reward, then next state, which becomes the state of the following moment.">
  <div class="rl-cap-top">
    <div class="rl-pixel">THE MOMENT</div>
    <div class="rl-sub">one turn of the reinforcement-learning loop</div>
  </div>

  <svg class="rl-svg" viewBox="27 43 546 362" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">

    <!-- ARROWS -->
    <g id="rl-a-top" class="arrow">
      <line class="ln" x1="240" y1="102" x2="350" y2="102"/>
      <polygon class="head" points="361,102 350,96.5 350,107.5"/>
    </g>
    <g id="rl-a-right" class="arrow">
      <line class="ln" x1="462" y1="152" x2="462" y2="286"/>
      <polygon class="head" points="462,297 456,286 468,286"/>
    </g>
    <g id="rl-a-bottom" class="arrow">
      <line class="ln" x1="360" y1="346" x2="250" y2="346"/>
      <polygon class="head" points="239,346 250,340 250,352"/>
    </g>
    <g id="rl-a-left" class="arrow closing">
      <line class="ln" x1="138" y1="296" x2="138" y2="162"/>
      <polygon class="head" points="138,151 130,162 146,162"/>
      <g class="chip">
        <rect class="pill" x="78" y="209" width="120" height="30" rx="8"/>
        <text class="lbl" x="138" y="222">becomes the</text>
        <text class="lbl" x="138" y="233">next state</text>
      </g>
    </g>

    <!-- NODES -->
    <g id="rl-n-state" class="node">
      <rect class="halo" x="35" y="51" width="206" height="102" rx="16"/>
      <rect class="box"  x="40" y="56" width="196" height="92" rx="12"/>
      <text class="title" x="138" y="98">STATE</text>
      <text class="sub"   x="138" y="116">what the dino sees</text>
      <text class="sub"   x="138" y="130">7 numbers</text>
    </g>
    <g id="rl-n-action" class="node">
      <rect class="halo" x="359" y="51" width="206" height="102" rx="16"/>
      <rect class="box"  x="364" y="56" width="196" height="92" rx="12"/>
      <text class="title" x="462" y="98">ACTION</text>
      <text class="sub"   x="462" y="116">run / jump / duck</text>
      <text class="sub"   x="462" y="130">3 choices</text>
    </g>
    <g id="rl-n-reward" class="node">
      <rect class="halo" x="359" y="295" width="206" height="102" rx="16"/>
      <rect class="box"  x="364" y="300" width="196" height="92" rx="12"/>
      <text class="title" x="462" y="342">REWARD</text>
      <text class="sub"   x="462" y="360">+alive&#160;&#160;+cleared</text>
      <text class="sub neg" x="462" y="374">&#8722;crashed</text>
    </g>
    <g id="rl-n-next" class="node">
      <rect class="halo" x="35" y="295" width="206" height="102" rx="16"/>
      <rect class="box"  x="40" y="300" width="196" height="92" rx="12"/>
      <text class="title" x="138" y="342">NEXT STATE</text>
      <text class="sub"   x="138" y="360">the world,</text>
      <text class="sub"   x="138" y="374">one step later</text>
    </g>

    <!-- GROUND + DINO (centre) -->
    <line class="rl-ground" x1="264" y1="267" x2="336" y2="267"/>
    <g id="rl-dino">
      <!-- ▼▼▼ DINO SIZE: change scale(3). translate must follow: x = 300 - 10*scale, y = 224 - 10.5*scale ▼▼▼ -->
      <g transform="translate(260,182) scale(3)" shape-rendering="crispEdges">
        <g id="rl-dino-px"></g>
        <rect class="rl-dino-hole" x="17" y="2" width="1" height="1"/>
        <rect class="rl-dino-hole" x="16" y="5" width="2" height="1"/>
      </g>
    </g>
  </svg>

  <div class="rl-cap-bot">
    the next state becomes the state of the following moment. that
    <b>closing arrow</b> is what makes it a loop.
  </div>
</div>

<script>
  (function(){
    var wrap = document.getElementById("rl-moment");
    if(!wrap) return;

    var DINO = [
      "............######..",
      "...........########.",
      "...........########.",
      "...........########.",
      "...........########.",
      "...........########.",
      "..........#########.",
      "..........#######...",
      "..##......####......",
      ".####....#####......",
      ".#############......",
      "...###########......",
      "...###########......",
      "....###########.....",
      "....###########.....",
      ".....########.......",
      ".....##...##........",
      ".....##...##........",
      ".....##...##........",
      ".....##...##........",
      ".....###..###......."
    ];
    var px = wrap.querySelector("#rl-dino-px");
    var NS = "http://www.w3.org/2000/svg";
    DINO.forEach(function(row, y){
      for(var x = 0; x < row.length; x++){
        if(row.charAt(x) === "#"){
          var r = document.createElementNS(NS, "rect");
          r.setAttribute("x", x);
          r.setAttribute("y", y);
          r.setAttribute("width", "1.05");
          r.setAttribute("height", "1.05");
          px.appendChild(r);
        }
      }
    });

    var dino = wrap.querySelector("#rl-dino");
    function jump(){
      if(!dino.animate) return;
      dino.animate(
        [
          { transform:"translateY(0px)",   easing:"cubic-bezier(.25,.75,.4,1)" },
          { transform:"translateY(-16px)", offset:.42, easing:"cubic-bezier(.6,0,.75,.35)" },
          { transform:"translateY(0px)" }
        ],
        { duration: 520 }
      );
    }

    var seq = [
      { node:"rl-n-state",  arrow:"rl-a-top",    ms:1150 },
      { node:"rl-n-action", arrow:"rl-a-right",  ms:1150 },
      { node:"rl-n-reward", arrow:"rl-a-bottom", ms:1150 },
      { node:"rl-n-next",   arrow:"rl-a-left",   ms:1900 }
    ];

    var nodes  = wrap.querySelectorAll(".node");
    var arrows = wrap.querySelectorAll(".arrow");
    var i = 0;

    function tick(){
      nodes.forEach(function(n){ n.classList.remove("on"); });
      arrows.forEach(function(a){ a.classList.remove("on"); });
      var s = seq[i];
      document.getElementById(s.node).classList.add("on");
      document.getElementById(s.arrow).classList.add("on");
      jump();
      i = (i + 1) % seq.length;
      setTimeout(tick, s.ms);
    }

    var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if(!reduce){ tick(); }
  })();
</script>

> The state is captured as seven numbers fed as input to the network: distance to the next obstacle, whether that obstacle is a cactus or a bird, its height, the dino's own height and vertical speed, the current game speed, and whether it is standing on the ground. The reward is simple. A small plus for staying alive each step, a plus one for clearing an obstacle, a minus one for crashing.

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Press+Start+2P&display=swap" rel="stylesheet">
<style>
  .rw-wrap{
    --paper:#ffffff; --line:#dadce0;
    --ink:#535353; --ink2:#9aa0a6; --text:#3c4043;
    --blue:#1a73e8; --red:#d93025;
    --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    --mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    --pixel:"Press Start 2P",var(--mono);

    box-sizing:border-box;
    max-width:640px;
    margin:0 auto;
    padding:16px 16px 12px;
    background:var(--paper);
    border:1px solid var(--line);
    border-radius:12px;
    font-family:var(--sans);
    color:var(--text);
  }
  .rw-wrap *{ box-sizing:border-box; }

  .rw-wrap .rw-cap-top{ text-align:center; margin:2px 0 8px; }
  .rw-wrap .rw-pixel{ font-family:var(--pixel); font-size:12px; line-height:1.5; letter-spacing:.5px; color:var(--text); }
  .rw-wrap .rw-sub{ margin-top:8px; font-size:12px; color:var(--ink2); letter-spacing:.2px; }

  .rw-wrap .rw-svg{ display:block; width:100%; height:auto; }

  .rw-wrap .rw-ground{ stroke:var(--ink2); stroke-width:2; stroke-linecap:round; }
  .rw-wrap .rw-ground-dash{ stroke:var(--ink2); stroke-width:2; stroke-linecap:round; stroke-dasharray:2 22; opacity:.7; animation:rw-scroll 1.1s linear infinite; }
  .rw-wrap .rw-ground-dash.stop{ animation-play-state:paused; }

  .rw-wrap #rw-dino-px rect{ fill:currentColor; }
  .rw-wrap #rw-dino{ color:var(--ink); transition:color .12s ease; }
  .rw-wrap #rw-dino.hit{ color:var(--red); }
  .rw-wrap #rw-dino.hit #rw-dino-bob{ animation-play-state:paused; }
  .rw-wrap .rw-dino-hole{ fill:var(--paper); }
  .rw-wrap #rw-dino-bob{ animation:rw-bob .24s infinite; }

  .rw-wrap #rw-cactus rect{ fill:var(--ink); }

  .rw-wrap .rw-sym{ font-family:var(--mono); font-weight:700; }
  .rw-wrap .rw-sym.plus{ fill:var(--ink2); font-size:15px; }
  .rw-wrap .rw-sym.plus1{ fill:var(--blue); font-size:22px; }
  .rw-wrap .rw-sym.minus1{ fill:var(--red);  font-size:22px; }

  .rw-wrap .rw-cap{ margin:8px 4px 2px; font-family:var(--mono); font-size:13px; letter-spacing:.4px; text-align:center; font-weight:700; transition:color .2s ease; min-height:1.2em; }
  .rw-wrap .rw-cap.step{ color:var(--ink2); }
  .rw-wrap .rw-cap.clear{ color:var(--blue); }
  .rw-wrap .rw-cap.crash{ color:var(--red); }

  @keyframes rw-scroll{ to{ stroke-dashoffset:-24; } }
  @keyframes rw-bob{ 0%,50%{ transform:translateY(0); } 50.01%,100%{ transform:translateY(-2px); } }

  @media (prefers-reduced-motion: reduce){
    .rw-wrap .rw-ground-dash{ animation:none !important; }
    .rw-wrap #rw-dino-bob{ animation:none !important; }
  }
</style>

<div id="rw-reward" class="rw-wrap" role="img"
     aria-label="The Chrome dino running: a small plus for each step it survives, a plus one for clearing a cactus, a minus one for crashing, looping.">
  <div class="rw-cap-top">
    <div class="rw-pixel">THE REWARD</div>
    <div class="rw-sub">three outcomes, on a loop</div>
  </div>

  <svg class="rw-svg" viewBox="0 8 600 150" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <line class="rw-ground" x1="16" y1="150" x2="584" y2="150"/>
    <line class="rw-ground-dash" x1="16" y1="150" x2="584" y2="150"/>

    <g id="rw-cactus" style="opacity:0">
      <rect x="9"  y="106" width="5" height="44"/>
      <rect x="3"  y="114" width="4" height="16"/>
      <rect x="3"  y="124" width="7" height="4"/>
      <rect x="16" y="120" width="4" height="16"/>
      <rect x="13" y="130" width="7" height="4"/>
    </g>

    <g id="rw-dino">
      <g id="rw-dino-bob">
        <g transform="translate(110,87) scale(3)" shape-rendering="crispEdges">
          <g id="rw-dino-px"></g>
          <rect class="rw-dino-hole" x="17" y="2" width="1" height="1"/>
          <rect class="rw-dino-hole" x="16" y="5" width="2" height="1"/>
        </g>
      </g>
    </g>

    <text id="rw-sym" class="rw-sym plus" x="150" y="78" text-anchor="middle" opacity="0"></text>
  </svg>

  <div class="rw-cap step" id="rw-caption">+ staying alive</div>
</div>

<script>
  (function(){
    var wrap = document.getElementById("rw-reward");
    if(!wrap) return;

    var DINO = [
      "............######..","...........########.","...........########.",
      "...........########.","...........########.","...........########.",
      "..........#########.","..........#######...","..##......####......",
      ".####....#####......",".#############......","...###########......",
      "...###########......","....###########.....","....###########.....",
      ".....########.......",".....##...##........",".....##...##........",
      ".....##...##........",".....##...##........",".....###..###......."
    ];
    var px = wrap.querySelector("#rw-dino-px");
    var NS = "http://www.w3.org/2000/svg";
    DINO.forEach(function(row, y){
      for(var x = 0; x < row.length; x++){
        if(row.charAt(x) === "#"){
          var r = document.createElementNS(NS, "rect");
          r.setAttribute("x", x); r.setAttribute("y", y);
          r.setAttribute("width", "1.05"); r.setAttribute("height", "1.05");
          px.appendChild(r);
        }
      }
    });

    var dino   = wrap.querySelector("#rw-dino");
    var cactus = wrap.querySelector("#rw-cactus");
    var sym    = wrap.querySelector("#rw-sym");
    var cap    = wrap.querySelector("#rw-caption");
    var dash   = wrap.querySelector(".rw-ground-dash");

    var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    var dAnim = null, sAnim = null;
    var timers = [];
    function later(fn, ms){ timers.push(setTimeout(fn, ms)); }
    function clearTimers(){ timers.forEach(clearTimeout); timers = []; }

    function setCap(text, cls){ cap.textContent = text; cap.className = "rw-cap " + cls; }

    function popSym(text, cls){
      sym.textContent = text;
      sym.setAttribute("class", "rw-sym " + cls);
      if(sAnim) sAnim.cancel();
      sAnim = sym.animate([
        { transform:"translateY(5px)",   opacity:0 },
        { transform:"translateY(-4px)",  opacity:1, offset:.28 },
        { transform:"translateY(-26px)", opacity:0 }
      ], { duration:1000, easing:"cubic-bezier(.2,.8,.3,1)" });
    }

    function jump(){
      if(dAnim) dAnim.cancel();
      dAnim = dino.animate([
        { transform:"translateY(0px)",   easing:"cubic-bezier(.25,.7,.4,1)" },
        { transform:"translateY(-60px)", offset:.42, easing:"cubic-bezier(.6,0,.75,.35)" },
        { transform:"translateY(0px)" }
      ], { duration:800 });
    }

    function shake(){
      if(dAnim) dAnim.cancel();
      dAnim = dino.animate([
        { transform:"translateX(0)" },   { transform:"translateX(-3px)", offset:.2 },
        { transform:"translateX(3px)", offset:.4 }, { transform:"translateX(-2px)", offset:.6 },
        { transform:"translateX(2px)", offset:.8 }, { transform:"translateX(0)" }
      ], { duration:380 });
    }

    function cactusShow(){ cactus.getAnimations().forEach(function(a){ a.cancel(); }); cactus.style.opacity = "1"; }
    function cactusHide(){ cactus.getAnimations().forEach(function(a){ a.cancel(); }); cactus.style.opacity = "0"; }
    function cactusRun(fromX, toX, dur){
      cactusShow();
      cactus.animate(
        [ { transform:"translateX(" + fromX + "px)" }, { transform:"translateX(" + toX + "px)" } ],
        { duration:dur, easing:"linear", fill:"forwards" }
      );
    }

    function beatStep(){
      clearTimers();
      setCap("+ staying alive", "step");
      cactusHide();
      later(function(){ popSym("+", "plus"); }, 500);
      schedule(beatClear, 1900);
    }
    function beatClear(){
      clearTimers();
      setCap("+1  cleared an obstacle", "clear");
      cactusRun(620, -80, 2200);
      later(jump, 1200);
      later(function(){ popSym("+1", "plus1"); }, 1900);
      schedule(beatCrash, 2600);
    }
    function beatCrash(){
      clearTimers();
      setCap("\u22121  crashed", "crash");
      cactusRun(620, 150, 1480);
      later(function(){
        dino.classList.add("hit");
        dash.classList.add("stop");
        shake();
        popSym("\u22121", "minus1");
      }, 1480);
      later(function(){
        dino.classList.remove("hit");
        dash.classList.remove("stop");
        cactus.animate([{ opacity:1 }, { opacity:0 }], { duration:260, fill:"forwards" });
      }, 2300);
      schedule(beatStep, 2600);
    }

    var nextT = null;
    function schedule(fn, ms){ nextT = setTimeout(fn, ms); }

    if(reduce){
      setCap("+ alive  \u00b7  +1 clear  \u00b7  \u22121 crash", "step");
      cactus.style.opacity = "1";
      cactus.style.transform = "translateX(360px)";
    } else {
      beatStep();
    }
  })();
</script>

> The game keeps a running memory of the most recent thirty thousand moments, called a replay buffer. As the dino improves, the moments it stores change, and so does the data it learns from. In reinforcement learning, the model writes its own training set.


### Algorithm
> The algorithm is a [Deep Q-Network](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf), the same method DeepMind used on Atari. The only real difference is the eyes. They fed raw pixels through a convolutional network and let it discover the ball on its own. I hand the dino seven numbers instead. That keeps the learning fast enough to watch live in a browser, and it separates the reinforcement learning from the computer vision. The mechanism underneath is identical.

<p align="center">
  <img src="/assets/dqn-act-and-learn.svg" alt="dqn" loading="lazy" decoding="async">
</p>

> Underneath, the learning half is a normal training loop, the kind any neural network runs. The input goes forward through the network and out comes a prediction. You score that prediction against a target, and the gap between them is the loss. The loss flows back through the network, the optimizer nudges the numbers to shrink it, and you go again. In supervised learning the target is easy: it's the label in your dataset. A DQN has no labels, so it has to build its own target. This part took me a while to get. The target is the reward it just earned plus its own guess of how good the next state is, a thing called the Bellman target: r + gamma · max Q(s', a'). Swap the label for that guess, and this half of the picture is the same loop as any other. The diagram above adds the other half: the agent playing to produce those moments, and the buffer that links the two.

##### The network
> At the centre of both loops is a tiny neural network. Seven inputs, one hidden layer of 64 units, three outputs. The three outputs are its guess of the future reward for each move: run, jump, duck. To play, it reads those three numbers and picks the biggest.

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  .nn-wrap{ max-width:900px; margin:0 auto; font-family:"JetBrains Mono",ui-monospace,monospace; }
  .nn-wrap .nn-svg{ display:block; width:100%; height:auto; }
  .nn-wrap text{ dominant-baseline:middle; }
 
  .nn-wrap .title{ fill:#9aa0a6; font-size:11px; letter-spacing:.14em; }
  .nn-wrap .layer{ fill:#535353; font-size:14px; font-weight:700; letter-spacing:.08em; }
  .nn-wrap .cnt{ fill:#9aa0a6; font-size:11px; }
  .nn-wrap .feat{ fill:#535353; font-size:12px; }
  .nn-wrap .cap{ fill:#3c4043; font-size:12.5px; font-family:-apple-system,"Segoe UI",Roboto,Arial,sans-serif; }
  .nn-wrap .region{ fill:none; stroke:#9aa0a6; stroke-width:1.2; stroke-dasharray:5 4; }
  .nn-wrap .regionlbl{ fill:#9aa0a6; font-size:11px; font-family:-apple-system,"Segoe UI",Roboto,Arial,sans-serif; }
 
  .nn-wrap .node,.nn-wrap .hnode,.nn-wrap .onode{ fill:#fff; stroke:#535353; stroke-width:1.6; }
  .nn-wrap .hnode{ transition:stroke .4s ease, stroke-width .4s ease; }
  .nn-wrap #nn-hidden.on .hnode{ stroke:#1a73e8; stroke-width:2.4; }
  .nn-wrap .onode{ transition:stroke .4s ease, stroke-width .4s ease; }
  .nn-wrap .onode.lit{ stroke:#1a73e8; stroke-width:2.6; }
 
  .nn-wrap .olbl{ fill:#535353; font-size:14px; font-weight:700; transition:fill .4s ease; }
  .nn-wrap .olbl.lit{ fill:#1a73e8; }
  .nn-wrap .oq{ fill:#9aa0a6; font-size:12px; transition:fill .4s ease; }
  .nn-wrap .oq.lit{ fill:#1a73e8; font-weight:700; }
 
  .nn-wrap .oarw{ stroke:#9aa0a6; stroke-width:2; fill:none; marker-end:url(#nn-g2); transition:stroke .4s ease, stroke-width .4s ease; }
  .nn-wrap .oarw.on{ stroke:#1a73e8; stroke-width:2.6; marker-end:url(#nn-b2); }
 
  .nn-wrap #nn-argmax-box{ transition:stroke .4s ease; }
  .nn-wrap #nn-argmax-box.on{ stroke:#1a73e8 !important; }
 
  .nn-wrap .arwb{ stroke:#1a73e8; stroke-width:2.5; fill:none; }
  .nn-wrap .actmax{ fill:#1a73e8; font-size:14px; font-weight:700; }
  .nn-wrap .dinolbl{ fill:#1a73e8; font-size:15px; font-weight:700; letter-spacing:.06em; }
 
  .nn-wrap .wireblue{ opacity:0; transition:opacity .5s ease; }
  .nn-wrap .wireblue.on{ opacity:.42; }
 
  .nn-wrap #nn-dino-act{ transform-box:view-box; transform-origin:1002px 134px; }
  .nn-wrap #nn-bird-fly{ animation:nn-fly .3s ease-in-out infinite alternate; }
  @keyframes nn-fly{ to{ transform:translateY(-2px); } }
 
  @media (prefers-reduced-motion: reduce){
    .nn-wrap .wireblue{ transition:none; }
    .nn-wrap #nn-bird-fly{ animation:none; }
  }
</style>
 
<div class="nn-wrap">
  <svg class="nn-svg" viewBox="0 -44 1180 684" xmlns="http://www.w3.org/2000/svg" role="img"
       aria-label="Dino Q-network: seven inputs feed a hidden layer feeding three output Q-values (run, jump, duck); argmax picks the largest and that action runs. The forward pass lights up blue and the chosen action cycles through run, jump and duck.">
    <defs>
      <marker id="nn-g2" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#9aa0a6"/></marker>
      <marker id="nn-b2" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#1a73e8"/></marker>
    </defs>
 
    <text class="title" x="40" y="-16">DINO Q-NETWORK ARCHITECTURE</text>
 
    <!-- wires (generated by script) -->
    <g id="nn-ih-grey" stroke="#535353" stroke-width="1" opacity="0.14"></g>
    <g id="nn-ho-grey" stroke="#535353" stroke-width="1" opacity="0.14"></g>
    <g id="nn-ih-blue" class="wireblue" stroke="#1a73e8" stroke-width="1.1"></g>
    <g id="nn-ho-blue" class="wireblue" stroke="#1a73e8" stroke-width="1.1"></g>
 
    <!-- input feature labels -->
    <text class="feat" x="228" y="60"  text-anchor="end">obstacle distance</text>
    <text class="feat" x="228" y="140" text-anchor="end">obstacle type</text>
    <text class="feat" x="228" y="220" text-anchor="end">obstacle height</text>
    <text class="feat" x="228" y="300" text-anchor="end">dino height</text>
    <text class="feat" x="228" y="380" text-anchor="end">dino velocity</text>
    <text class="feat" x="228" y="460" text-anchor="end">game speed</text>
    <text class="feat" x="228" y="540" text-anchor="end">on ground?</text>
 
    <!-- input nodes -->
    <circle class="node" cx="250" cy="60"  r="15"/><circle class="node" cx="250" cy="140" r="15"/><circle class="node" cx="250" cy="220" r="15"/><circle class="node" cx="250" cy="300" r="15"/><circle class="node" cx="250" cy="380" r="15"/><circle class="node" cx="250" cy="460" r="15"/><circle class="node" cx="250" cy="540" r="15"/>
 
    <!-- hidden nodes -->
    <g id="nn-hidden">
      <circle class="hnode" cx="520" cy="70"  r="14"/><circle class="hnode" cx="520" cy="140" r="14"/><circle class="hnode" cx="520" cy="210" r="14"/><circle class="hnode" cx="520" cy="280" r="14"/><circle class="hnode" cx="520" cy="350" r="14"/><circle class="hnode" cx="520" cy="420" r="14"/><circle class="hnode" cx="520" cy="490" r="14"/><circle class="hnode" cx="520" cy="560" r="14"/>
    </g>
 
    <!-- output nodes (Q-values) -->
    <circle id="nn-out-run"  class="onode" cx="790" cy="230" r="16"/>
    <circle id="nn-out-jump" class="onode" cx="790" cy="320" r="16"/>
    <circle id="nn-out-duck" class="onode" cx="790" cy="410" r="16"/>
    <text id="nn-lbl-run"  class="olbl" x="815" y="230">RUN</text>  <text id="nn-q-run"  class="oq" x="905" y="230">Q 4.55</text>
    <text id="nn-lbl-jump" class="olbl" x="815" y="320">JUMP</text> <text id="nn-q-jump" class="oq" x="905" y="320">Q 4.10</text>
    <text id="nn-lbl-duck" class="olbl" x="815" y="410">DUCK</text> <text id="nn-q-duck" class="oq" x="905" y="410">Q 3.98</text>
 
    <!-- layer titles + counts -->
    <text class="layer" x="250" y="26" text-anchor="middle">INPUT</text>
    <text class="cnt"   x="250" y="580" text-anchor="middle">7 nodes</text>
    <text class="layer" x="520" y="26" text-anchor="middle">HIDDEN LAYER</text>
    <text class="cnt"   x="520" y="595" text-anchor="middle">64 nodes, ReLU  (8 shown)</text>
    <text class="layer" x="790" y="180" text-anchor="middle">OUTPUT</text>
    <text class="cnt"   x="790" y="452" text-anchor="middle">3 nodes, linear</text>
 
    <!-- selection region (outside the network) -->
    <rect class="region" x="960" y="150" width="196" height="320" rx="12"/>
    <text class="regionlbl" x="1058" y="168" text-anchor="middle">outside the network</text>
 
    <!-- output -> argmax arrows -->
    <path id="nn-arw-run"  class="oarw" d="M806,230 C880,240 900,300 984,312"/>
    <path id="nn-arw-jump" class="oarw" d="M806,320 L984,320"/>
    <path id="nn-arw-duck" class="oarw" d="M806,410 C880,400 900,340 984,328"/>
 
    <!-- argmax box -->
    <rect id="nn-argmax-box" x="990" y="292" width="130" height="60" rx="10" fill="#fff" stroke="#dadce0" stroke-width="1.5"/>
    <text class="olbl" x="1055" y="312" text-anchor="middle" style="fill:#535353">argmax</text>
    <text class="cnt"  x="1055" y="332" text-anchor="middle">pick max Q</text>
 
    <!-- argmax -> action (blue) -->
    <path class="arwb" d="M1055,292 C1055,250 1058,220 1060,204" marker-end="url(#nn-b2)"/>
    <text id="nn-action-label" class="actmax" x="1058" y="188" text-anchor="middle">ACTION: RUN</text>
    <text class="cnt" x="1058" y="440" text-anchor="middle">2% random</text>
    <text class="cnt" x="1058" y="456" text-anchor="middle">while training</text>
 
    <!-- dino scene (the acting part) -->
    <line x1="962" y1="134" x2="1150" y2="134" stroke="#9aa0a6" stroke-width="1.5"/>
 
    <!-- moving obstacles: cactus for jump, bird for duck (hidden until their action) -->
    <g id="nn-cactus-obs" style="opacity:0" fill="#535353">
      <rect x="4" y="112" width="3" height="22"/>
      <rect x="0" y="117" width="2" height="9"/>
      <rect x="0" y="122" width="4" height="2"/>
      <rect x="8" y="119" width="2" height="9"/>
      <rect x="6" y="124" width="4" height="2"/>
    </g>
    <g id="nn-bird-obs" style="opacity:0">
      <g id="nn-bird-fly">
        <g transform="translate(0,90) scale(1.6)" shape-rendering="crispEdges" fill="#535353">
          <g id="nn-bird-px"></g>
        </g>
      </g>
    </g>
 
    <g id="nn-dino-act">
      <g transform="translate(982,92) scale(2)" shape-rendering="crispEdges">
        <g id="nn-dino-px" fill="#535353"></g>
        <rect fill="#fff" x="17" y="2" width="1" height="1"/>
        <rect fill="#fff" x="16" y="5" width="2" height="1"/>
      </g>
    </g>
 
    <!-- action label above the dino: announced before the forward pass -->
    <text id="nn-dino-label" class="dinolbl" x="1002" y="54" text-anchor="middle" opacity="0"></text>
 
    <!-- caption -->
    <text class="cap" x="40" y="616">The 3 outputs are Q-values (predicted future reward per action), not probabilities. There is no softmax.</text>
  </svg>
</div>
 
<script>
  (function(){
    var NS = "http://www.w3.org/2000/svg";
    function id(s){ return document.getElementById(s); }
    function mkline(x1,y1,x2,y2){ var l=document.createElementNS(NS,"line"); l.setAttribute("x1",x1); l.setAttribute("y1",y1); l.setAttribute("x2",x2); l.setAttribute("y2",y2); return l; }
 
    var IN_Y=[60,140,220,300,380,460,540], HID_Y=[70,140,210,280,350,420,490,560], OUT_Y=[230,320,410];
    var IN_X=250, HID_X=520, OUT_X=790;
    var ihg=id("nn-ih-grey"), ihb=id("nn-ih-blue"), hog=id("nn-ho-grey"), hob=id("nn-ho-blue");
    IN_Y.forEach(function(iy){ HID_Y.forEach(function(hy){ ihg.appendChild(mkline(IN_X,iy,HID_X,hy)); ihb.appendChild(mkline(IN_X,iy,HID_X,hy)); }); });
    HID_Y.forEach(function(hy){ OUT_Y.forEach(function(oy){ hog.appendChild(mkline(HID_X,hy,OUT_X,oy)); hob.appendChild(mkline(HID_X,hy,OUT_X,oy)); }); });
 
    // dino pixel art
    var DINO = [
      "............######..","...........########.","...........########.",
      "...........########.","...........########.","...........########.",
      "..........#########.","..........#######...","..##......####......",
      ".####....#####......",".#############......","...###########......",
      "...###########......","....###########.....","....###########.....",
      ".....########.......",".....##...##........",".....##...##........",
      ".....##...##........",".....##...##........",".....###..###......."
    ];
    var BIRD = [
      "...............#",".............###","...........####.",".........#####..",
      "#......######...","##############..","...####..##.....","....##.........."
    ];
    function fillPx(group, bm){
      bm.forEach(function(row,y){ for(var x=0;x<row.length;x++){ if(row.charAt(x)==="#"){ var r=document.createElementNS(NS,"rect"); r.setAttribute("x",x); r.setAttribute("y",y); r.setAttribute("width","1.05"); r.setAttribute("height","1.05"); group.appendChild(r);} } });
    }
    fillPx(id("nn-dino-px"), DINO);
    fillPx(id("nn-bird-px"), BIRD);
 
    var dinoAct = id("nn-dino-act");
    var dinoLabel = id("nn-dino-label");
    var cactusObs = id("nn-cactus-obs"), birdObs = id("nn-bird-obs");
    function hideObstacles(){ [cactusObs,birdObs].forEach(function(o){ o.getAnimations().forEach(function(a){ a.cancel(); }); o.style.opacity="0"; }); }
    function scrollObstacle(o){
      o.getAnimations().forEach(function(a){ a.cancel(); });
      o.style.opacity="1";
      o.animate([{transform:"translateX(1185px)"},{transform:"translateX(925px)"}], {duration:1700, easing:"linear", fill:"forwards"});
    }
 
    var actions = ["run","jump","duck"];
    var NAME = { run:"RUN", jump:"JUMP", duck:"DUCK" };
    var Q = {
      run:  { run:"4.55", jump:"4.10", duck:"3.98" },
      jump: { run:"4.12", jump:"4.62", duck:"4.05" },
      duck: { run:"3.95", jump:"4.18", duck:"4.60" }
    };
 
    function setQ(a){ ["run","jump","duck"].forEach(function(k){ id("nn-q-"+k).textContent = "Q "+Q[a][k]; }); }
    function lightOut(a){ id("nn-out-"+a).classList.add("lit"); id("nn-lbl-"+a).classList.add("lit"); id("nn-q-"+a).classList.add("lit"); }
    function clearBlue(){
      id("nn-ih-blue").classList.remove("on"); id("nn-ho-blue").classList.remove("on");
      id("nn-hidden").classList.remove("on"); id("nn-argmax-box").classList.remove("on");
      ["run","jump","duck"].forEach(function(a){
        id("nn-out-"+a).classList.remove("lit"); id("nn-lbl-"+a).classList.remove("lit");
        id("nn-q-"+a).classList.remove("lit"); id("nn-arw-"+a).classList.remove("on");
      });
    }
 
    function dinoDo(a){
      if(!dinoAct.animate) return;
      if(a==="run"){
        dinoAct.animate([
          {transform:"translateY(0)"},{transform:"translateY(-4px)",offset:.2},
          {transform:"translateY(0)",offset:.4},{transform:"translateY(-4px)",offset:.6},
          {transform:"translateY(0)",offset:.8},{transform:"translateY(-3px)",offset:.9},
          {transform:"translateY(0)"}
        ], { duration:850 });
      } else if(a==="jump"){
        dinoAct.animate([
          {transform:"translateY(0)", easing:"cubic-bezier(.25,.7,.4,1)"},
          {transform:"translateY(-32px)", offset:.42, easing:"cubic-bezier(.6,0,.75,.35)"},
          {transform:"translateY(0)"}
        ], { duration:760 });
      } else {
        dinoAct.animate([
          {transform:"scale(1,1)"},
          {transform:"scale(1.15,.55)", offset:.18},
          {transform:"scale(1.15,.55)", offset:.72},
          {transform:"scale(1,1)"}
        ], { duration:950 });
      }
    }
 
    function announce(a){
      dinoLabel.textContent = NAME[a];
      dinoLabel.style.opacity = "1";
      if(dinoLabel.animate){
        dinoLabel.getAnimations().forEach(function(x){ x.cancel(); });
        dinoLabel.animate([
          { opacity:0, transform:"translateY(5px)" },
          { opacity:1, transform:"translateY(0)" }
        ], { duration:350, easing:"cubic-bezier(.2,.8,.3,1)" });
      }
    }
 
    var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
 
    var ti=[];
    function at(fn,ms){ ti.push(setTimeout(fn,ms)); }
    function clr(){ ti.forEach(clearTimeout); ti=[]; }
 
    var idx=0;
    function iteration(){
      clr();
      var a=actions[idx];
      setQ(a);
      announce(a);                                                       // 1) label above the dino first
      at(function(){ id("nn-ih-blue").classList.add("on"); }, 800);      // 2) forward pass begins
      at(function(){ id("nn-hidden").classList.add("on"); }, 1400);      //    hidden nodes
      at(function(){ id("nn-ho-blue").classList.add("on"); }, 2000);     //    hidden -> output wires
      at(function(){ lightOut(a); }, 2600);                              //    predicted output node
      at(function(){ if(a==="jump") scrollObstacle(cactusObs); else if(a==="duck") scrollObstacle(birdObs); }, 2800); // obstacle rolls in
      at(function(){                                                     //    node -> argmax + action name
        id("nn-arw-"+a).classList.add("on");
        id("nn-argmax-box").classList.add("on");
        id("nn-action-label").textContent = "ACTION: "+NAME[a];
      }, 3200);
      at(function(){ dinoDo(a); }, 3700);                                // 3) dino performs the action
      at(function(){ clearBlue(); hideObstacles(); }, 4700);            // reset for next forward pass
      at(function(){ idx=(idx+1)%actions.length; iteration(); }, 5300);
    }
 
    if(reduce){
      setQ("jump"); id("nn-ih-blue").classList.add("on"); id("nn-hidden").classList.add("on");
      id("nn-ho-blue").classList.add("on"); lightOut("jump"); id("nn-arw-jump").classList.add("on");
      id("nn-argmax-box").classList.add("on"); id("nn-action-label").textContent = "ACTION: JUMP";
      cactusObs.style.opacity="1"; cactusObs.style.transform="translateX(1052px)";
      dinoLabel.textContent="JUMP"; dinoLabel.style.opacity="1";
    } else {
      iteration();
    }
  })();
</script>

##### Acting: explore, then exploit
> When the agent plays, it does not always trust the network. Early on it acts almost at random: this is the exploration rate, epsilon, and it starts near one. As it plays, epsilon decays toward 0.02, so it leans more and more on what the network has learned. Every moment it lives, chosen by chance or by the network, is stored in the replay buffer for later.

##### Experience replay and the target network
> The learning happens separately, on a random batch pulled back out of the buffer. Two tricks make this work, and I only understood why once I saw what broke without them. The first is that random sampling itself, called experience replay. If the network learned from each moment in the order it happened, back-to-back frames would look almost identical and the training would wobble. Pulling a random mix breaks that. The second is the target network, a frozen copy of the main network that works out the target to aim at. It gets updated to match the live network only every so often. Without it, the network is chasing a target that moves every time it changes, and the whole thing falls apart. Repeat the loop enough times and guesses that started as noise slowly settle into something that plays.

### Compute
> Here is the part I like most. None of this runs in a data centre. It runs in a browser tab, on your own CPU. No GPU, no server, no cloud. The same kind of agent at DeepMind trained for days on powerful hardware. The dino gets good in a minute or two, because the problem is small and the state is seven numbers instead of a whole screen. My first run reached almost 5 million training steps across nearly 11,000 episodes in less than ten minutes, all on a laptop, in the browser.

<p align="center">
  <img src="/assets/first_run.png" loading="lazy" decoding="async">
</p>

### Evaluation

#### Approach
> To test whether it was actually learning, I set up a small experiment. I ran it for 10,000 episodes with the difficulty ramping up over time. Every 1,000 episodes I saved a snapshot of the network, giving me ten checkpoints. Then I tested each one frozen, with exploration off, over 100 episodes, so every checkpoint faced the same fair test

#### Results
<p align="center">
  <img src="/assets/checkpoints.png" loading="lazy" decoding="async">
</p>
> The scores had some variance. ep3000 cleared 55.9 obstacles, the middle collapsed to near zero, then ep9000 spiked to its best at 82.9 before the final checkpoint fell to 0.0. The best model wasn't the last one, it was ep9000. This up-and-down is a known problem with plain DQN, sometimes called catastrophic forgetting: the network finds a good way to play, then drifts off it, again and again. Saving a snapshot every 1,000 episodes is what let me catch the good one instead of shipping the final weights, which ran straight into the first cactus. The skill lives in the weights at one moment, not in any lasting understanding, and the checkpoints are how I catch it at its best.

### Deployment

> Deployment was simple. The compute runs in the browser, as a single static HTML page.

<p align="center">
  <img src="/assets/deployement.png" loading="lazy" decoding="async">
</p>

[Download it and train your own dino](/assets/dqn-dino-console.html)

> The page is interactive. You can start and pause training, speed it up, take the controls yourself to feel the task the network is learning, snapshot weights, run the frozen evaluation, and scroll the learning curve back to the first episode. The aim is to watch the dino learn and improve over time.

### Conclusion
> I set out to understand how reinforcement learning works through implementation. This project gave me a useful way to think about how an agent learns inside a virtual environment. Given some constraints and a clear goal, the agent learns by taking action, getting feedback as rewards, and updating a neural network. It learned its game the way I'm trying to learn this field. Not by being told the rules, but by playing, failing, and slowly turning noise into something that works.

-----
References
- [AlphaGo](https://www.alphagomovie.com/) - the DeepMind documentary free to watch on Youtube
- [DQN Breakout](https://www.youtube.com/watch?v=TmPfTpjtdgg) - video showing improvement in the performance of DQN over training
- [Deep Q-Network](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf) - paper with initial DQN algorithm
- [Dinosaur Game](https://en.wikipedia.org/wiki/Dinosaur_Game) - the environment, available whenever your internet drops
