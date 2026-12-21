'use strict';
async function initP2(){
  const root=$('#p2');
  const R=await api('results');
  const st={name:'Exp1_N30',n:40,snakes:3,ladders:3,seed:1,policy:'q',rseed:0};
  let B=null, q=null, game=null, timer=null, token=null, trailEl=null;

  const boardBox=h('div',{class:'board'}), say=h('p',{class:'say','aria-live':'polite'}), hist=h('div'), facts=h('div',{class:'stats'}), trainBox=h('div');
  const dice=h('div',{class:'dice'},[1,2,3,4,5,6].map(d=>h('button',{type:'button',text:d,'aria-label':'Roll '+d,onclick:()=>{step(d-1)}})));
  const bStep=h('button',{type:'button',text:'Step',onclick:()=>{stop();auto()}}), bBack=h('button',{type:'button',text:'Back',onclick:()=>{stop();back()}});
  const bPlay=h('button',{type:'button',class:'primary',text:'Play',onclick:()=>timer?stop():play()}), bReset=h('button',{type:'button',text:'Reset',onclick:()=>reset()});
  const route=h('input',{type:'checkbox',checked:true,onchange:()=>drawBoard()});
  const custom=h('div',{class:'bar'},
    slider('Squares',20,100,5,st.n,v=>{st.n=v;load()}), slider('Snakes',1,12,1,st.snakes,v=>{st.snakes=v;load()}),
    slider('Ladders',1,12,1,st.ladders,v=>{st.ladders=v;load()}), slider('Board seed',0,99,1,st.seed,v=>{st.seed=v;load()}));
  custom.hidden=true;

  const xy=sq=>{const r=Math.floor((sq-1)/10), c0=(sq-1)%10, c=r%2?9-c0:c0; return [c*60+30, (Math.ceil(B.n/10)-1-r)*60+30];};
  const params=()=>({name:st.name,n:st.n,snakes:st.snakes,ladders:st.ladders,seed:st.seed,rseed:st.rseed});

  function action(pos,t){
    if(st.policy==='manual')return null;
    if(st.policy==='random')return B.random[t];
    if(st.policy==='q')return q?q.actions[pos]:null;
    return B[st.policy][pos];
  }
  function move(pos,a){       // same rules as SnakesLaddersEnv.step
    const t=pos+a+1; if(t>B.n)return {to:pos,r:-10,kind:'overshoot'};
    if(t===B.n)return {to:t,r:100,kind:'goal'};
    if(B.ladders[t]!=null)return {to:B.ladders[t],r:20,kind:'ladder',via:t};
    if(B.snakes[t]!=null)return {to:B.snakes[t],r:-20,kind:'snake',via:t};
    return {to:t,r:-1,kind:'move'};
  }
  function step(a){
    if(!game||game.done)return;
    const m=move(game.pos,a); game.hist.push({from:game.pos,roll:a+1,...m}); game.pos=m.to;
    game.done=m.kind==='goal'||game.hist.length>=B.cap; render();
  }
  function auto(){const a=action(game.pos,game.hist.length); if(a!=null)step(a);}
  function back(){const m=game.hist.pop(); if(!m)return; game.pos=m.from; game.done=false; render();}
  function play(){ if(game.done)reset(); if(action(game.pos,game.hist.length)==null)return; bPlay.textContent='Pause'; timer=setInterval(()=>{auto(); if(game.done)stop();},650); }
  function stop(){clearInterval(timer);timer=null;bPlay.textContent='Play';}
  function reset(){stop(); game={pos:1,hist:[],done:false}; render();}

  function drawBoard(){
    const rows=Math.ceil(B.n/10), H=rows*60;
    const svg=s('svg',{viewBox:`0 0 600 ${H}`,role:'img','aria-label':'Snakes and ladders board'});
    for(let i=1;i<=B.n;i++){const [x,y]=xy(i);
      svg.append(s('rect',{x:x-29,y:y-29,width:58,height:58,rx:7,fill:i===B.n?'var(--accent)':(i%2?'var(--sq-a)':'var(--sq-b)')}),
        s('text',{x:x-23,y:y-15,style:'font-size:11px'+(i===B.n?';fill:#fff':''),text:i}));}
    if(route.checked){const pts=[1]; let p=1; for(let i=0;i<B.cap&&p!==B.n;i++){p=move(p,B.bfs[p]).to; pts.push(p);}
      svg.append(s('polyline',{points:pts.map(p=>xy(p).join(',')).join(' '),fill:'none',stroke:'var(--s1)','stroke-width':12,opacity:.2,'stroke-linejoin':'round','stroke-linecap':'round'}));}
    for(const [a,b] of Object.entries(B.ladders)){
      const [x1,y1]=xy(+a),[x2,y2]=xy(b), len=Math.hypot(x2-x1,y2-y1), px=-(y2-y1)/len*8, py=(x2-x1)/len*8;
      const g=s('g',{stroke:'var(--ladder)','stroke-width':4,'stroke-linecap':'round',opacity:.85});
      g.append(s('line',{x1:x1+px,y1:y1+py,x2:x2+px,y2:y2+py}), s('line',{x1:x1-px,y1:y1-py,x2:x2-px,y2:y2-py}));
      for(let t=16;t<len-8;t+=18){const cx=x1+(x2-x1)*t/len, cy=y1+(y2-y1)*t/len; g.append(s('line',{x1:cx+px,y1:cy+py,x2:cx-px,y2:cy-py,'stroke-width':3}));}
      svg.append(hover(g,`Ladder ${a} up to ${b}: +20`));
    }
    for(const [a,b] of Object.entries(B.snakes)){
      const [x1,y1]=xy(+a),[x2,y2]=xy(b), len=Math.hypot(x2-x1,y2-y1), px=-(y2-y1)/len*34, py=(x2-x1)/len*34;
      const path=`M${x1},${y1} C${x1+(x2-x1)*.33+px},${y1+(y2-y1)*.33+py} ${x1+(x2-x1)*.66-px},${y1+(y2-y1)*.66-py} ${x2},${y2}`;
      const g=s('g',{fill:'none',opacity:.85}, s('path',{d:path,stroke:'var(--snake)','stroke-width':9,'stroke-linecap':'round'}),
        s('path',{d:path,stroke:'#fff','stroke-width':2,'stroke-dasharray':'2 9',opacity:.8}),
        s('circle',{cx:x1,cy:y1,r:9,fill:'var(--snake)'}), s('circle',{cx:x1-3,cy:y1-2,r:2,fill:'#fff'}), s('circle',{cx:x1+3,cy:y1-2,r:2,fill:'#fff'}));
      svg.append(hover(g,`Snake ${a} down to ${b}: -20`));
    }
    trailEl=s('polyline',{fill:'none',stroke:'var(--ink)','stroke-width':2.5,'stroke-dasharray':'1 7','stroke-linecap':'round'});
    token=s('g',{class:'token'}, s('circle',{r:15,fill:'#f7c531',stroke:'#14181d','stroke-width':3}));
    svg.append(trailEl,token); boardBox.replaceChildren(svg); render();
  }
  function render(){
    if(!B||!token)return;
    const [x,y]=xy(game.pos); token.style.transform=`translate(${x}px,${y}px)`;
    trailEl.setAttribute('points',[1,...game.hist.map(m=>m.to)].map(p=>xy(p).join(',')).join(' '));
    const last=game.hist.at(-1), ret=game.hist.reduce((a,m)=>a+m.r,0);
    const text=!last?'Start on square 1.': ({goal:`Rolled ${last.roll} and reached the goal.`,ladder:`Rolled ${last.roll}: ladder from ${last.via} to ${last.to}.`,
      snake:`Rolled ${last.roll}: snake from ${last.via} to ${last.to}.`,overshoot:`Rolled ${last.roll}: past the end, so stay on ${last.to}.`,move:`Rolled ${last.roll} to square ${last.to}.`})[last.kind];
    say.textContent=text+(game.done&&last&&last.kind!=='goal'?' Step limit reached.':'');
    facts.replaceChildren(stat(game.hist.length,'moves so far'), stat(B.opt,'best possible (BFS)'), stat(ret,'total reward'));
    const manual=st.policy==='manual';
    dice.querySelectorAll('button').forEach(b=>b.disabled=game.done); dice.hidden=!manual;
    bStep.disabled=bPlay.disabled=manual||(st.policy==='q'&&!q); if(game.done)bStep.disabled=true; bBack.disabled=!game.hist.length;
    hist.replaceChildren(table(['Move','Roll','From','To','Reward'], game.hist.map((m,i)=>[i+1,m.roll,m.from,m.to,(m.r>0?'+':'')+m.r]).reverse().slice(0,40)));
  }

  /* train Q-learning or SARSA now */
  let algo='QLearning', episodes=3000, loadId=0;
  const trainOut=h('div');
  const bTrain=h('button',{type:'button',class:'primary',text:'Train now',onclick:()=>train()});
  async function train(){
    const id=loadId; bTrain.disabled=true; trainOut.classList.add('busy');
    try{
      const res=await api('train',{...params(),algo,episodes});
      if(id!==loadId)return;
      q=res;
      trainOut.replaceChildren(
        h('p',{class:'say',text:`${res.algo==='SARSA'?'SARSA':'Q-learning'} trained ${res.episodes} episodes in ${res.secs.toFixed(1)} s. Greedy policy: ${res.eval_moves} moves${res.eval_success?'':' and never finishes'}, best possible is ${B.opt}.`}),
        lineChart([{name:'moves per episode',color:'var(--accent)',pts:res.curve}],{hgt:200,xlab:'training episode',ylab:'moves',ymin:0,refs:[{y:B.opt,label:'BFS optimum'}]}));
      reset();
    }catch(e){fail(trainOut,e)}
    finally{bTrain.disabled=false; trainOut.classList.remove('busy');}
  }
  async function load(){
    stop(); q=null; const id=++loadId; boardBox.classList.add('busy');
    try{
      const b=await api('board',params()); if(id!==loadId)return;
      B=b; game={pos:1,hist:[],done:false};
      episodes={Exp1_N30:3000,Exp2_N50:6000,Exp3_N100:15000}[st.name]||6000; epSel.input.value=episodes;
      trainOut.replaceChildren(h('p',{class:'say',text:'Not trained on this board yet.'}));
      drawBoard(); if(st.policy==='q') train();
    }catch(e){fail(boardBox,e)} finally{boardBox.classList.remove('busy')}
  }
  const epSel=select('Episodes',[['200','200'],['750','750'],['3000','3,000'],['6000','6,000'],['15000','15,000']],'3000',v=>episodes=+v);

  /* saved training curves */
  const ALGOS=[['QLearning','Q-learning','var(--s1)'],['SARSA','SARSA','var(--s2)'],['DQN','DQN','var(--s3)'],['PPO','PPO','var(--s4)'],['A2C','A2C','#c64d86']];
  const cv={cfg:'Exp2_N50',key:'lengths',win:100,logx:'1'}; const on=new Set(['QLearning','PPO','A2C']);
  const curveBox=h('div'); let curveData=null, curveId=0;
  async function curves(){
    const id=++curveId; curveBox.classList.add('busy');
    const d=await api('curves',cv); if(id!==curveId)return; curveData=d; drawCurves(); curveBox.classList.remove('busy');
  }
  function drawCurves(){
    const series=ALGOS.filter(([k])=>on.has(k)&&curveData.series[k]).map(([k,n,c])=>{const d=curveData.series[k]; return {name:n,color:c,pts:d.x.map((x,i)=>[x,d.y[i],d.sd[i]])};});
    if(!series.length){curveBox.replaceChildren(h('p',{text:'Pick at least one algorithm.'}));return;}
    const lab={lengths:'moves per episode',returns:'reward per episode',successes:'success rate'}[cv.key];
    curveBox.replaceChildren(lineChart(series,{w:900,hgt:330,xlab:'training episode',ylab:lab,logx:cv.logx==='1',logy:cv.key==='lengths',ymin:cv.key==='lengths'?Math.max(1,curveData.opt-2):null,
      refs:cv.key==='lengths'?[{y:curveData.opt,label:'BFS optimum'}]:[]}), legend(series.map(x=>[x.color,x.name])));
  }
  const algoBar=h('div',{class:'bar'},ALGOS.map(([k,n,c])=>h('label',{},h('input',{type:'checkbox',checked:on.has(k),onchange:e=>{e.target.checked?on.add(k):on.delete(k);drawCurves()}}),h('span',{style:`width:11px;height:11px;border-radius:50%;background:${c}`}),n)));

  /* challenges */
  const pct=v=>(v*100).toFixed(1)+'%', f1=v=>(+v).toFixed(1);
  const CH={
    random:['Random dice','You pick one die or two, the roll is random. Expected turns to finish.',()=>[table(['Board','Optimal (exact)','Always one die','Always two dice','Q-learning','Q agrees with optimal'],
      R.random_dice.map(r=>[r.cfg,f1(r.exact_opt_expected_turns),f1(r.always_one_die[1]),f1(r.always_two_dice_min[1]),f1(r.algos.QLearning.turns),pct(r.algos.QLearning.agree)]))]],
    shield:['Snake shield','One shield that cancels a snake bite. Expected turns.',()=>[table(['Board','Optimal, no shield','Optimal, shield','Q, no shield','Q, shield'],
      R.shield.map(r=>[r.cfg,f1(r.no_shield.opt_turns),f1(r.shield.opt_turns),f1(r.no_shield.q_turns),f1(r.shield.q_turns)]))]],
    dynamic:['Changing board','Tested on 50 boards never seen in training. Looking at nearby squares generalises; position alone does not.',()=>[table(['State the agent sees','Finishes','Moves over optimal','Optimal games'],
      Object.entries(R.dynamic).map(([k,v])=>[k,pct(v.success),v.moves_over_opt.toFixed(2),pct(v.optimal)])), figures([['dynamic_adaptation.png','Adaptation to a new board']])]],
    multi:['Two players','Win rate of the learned agent against different opponents. Mirror shows the same policy against itself.',()=>[table(['Board','Opponent','Agent wins','Mirror'],
      Object.entries(R.multiplayer).flatMap(([b,o])=>Object.entries(o).map(([n,v])=>[b,n,pct(v.win),pct(v.mirror_win)])))]],
    large:['Large boards','DQN against tabular Q-learning as the board grows.',()=>[table(['Board','Algorithm','Seed','BFS optimum','Greedy moves','Success','Seconds'],
      R.large.map(r=>[r.name,r.algo,r.seed,r.opt,r.eval_moves,pct(r.eval_success),f1(r.secs)]))]],
    shaping:['Reward shaping','Bonuses that can be farmed in a loop make the agent stop finishing.',()=>[table(['Board','Reward','Solved','Optimal','Greedy moves','Episodes to converge'],
      R.shaping.map(r=>[r.board,r.variant,r.solved,r.optimal,r.eval_moves,r.conv_eps==null?'never':Math.round(r.conv_eps)])), figures([['reward_shaping.png','Reward shaping']])]]};
  const chBox=h('div'), chWhat=h('p');
  const challenge=k=>{chWhat.textContent=CH[k][1]; chBox.replaceChildren(...CH[k][2]());};
  const main=R.summary.map(r=>[r.Config.replace('Exp','Board ').replace('_',', '),r.Algorithm,r.BFS_optimal_moves,r.Eval_avg_moves,r.Eval_avg_return,r.Optimal_in_seeds,Math.round(r.Episodes_to_converge),r.Train_secs.toFixed(1)]);

  /* algorithm comparison */
  const METRICS={conv:['Episodes to converge','Episodes_to_converge',v=>Math.round(v).toLocaleString(),'First episode where the rolling mean is within 1.25 times the optimum. Lower is better.'],
    secs:['Training time','Train_secs',v=>v.toFixed(1)+' s','Wall clock seconds. Lower is better.'],
    moves:['Greedy moves','Eval_avg_moves',v=>v.toFixed(2),'Moves taken by the learned policy. The dashed line is the BFS optimum.'],
    ret:['Return','Eval_avg_return',v=>v.toFixed(1),'Total reward of the learned policy. Higher is better.']};
  let metric='conv'; const cmpBox=h('div'), cmpWhat=h('p');
  function compare(){
    const [,key,fmt,text]=METRICS[metric]; cmpWhat.textContent=text;
    cmpBox.replaceChildren(h('div',{class:'trio'},['Exp1_N30','Exp2_N50','Exp3_N100'].map((cfg,i)=>{
      const rows=R.summary.filter(r=>r.Config===cfg);
      const max=Math.max(...R.summary.filter(r=>metric==='moves'?r.Config===cfg:true).map(r=>r[key]))*1.04;
      return h('div',{},h('h3',{text:[30,50,100][i]+' squares'}),barChart(rows.map(r=>({name:r.Algorithm==='QLearning'?'Q-learning':r.Algorithm,value:r[key],color:ALGOS.find(a=>a[0]===r.Algorithm)[2]})),
        {w:330,label:78,max,fmt,refs:metric==='moves'?[{x:rows[0].BFS_optimal_moves}]:[]}));
    })));
  }

  root.replaceChildren(
    h('h1',{text:'The agent picks the dice, and learns the shortest way to the end.'}),
    h('p',{class:'lede',text:'Snakes and ladders as a reinforcement learning problem: five algorithms, three board sizes, six extra challenges. Compare a random player with a trained one, or take the dice yourself.'}),
    jumps([['p2-play','Play the board'],['p2-compare','Compare algorithms'],['p2-graphs','Key graphs'],['p2-challenges','Challenges']]),
    h('div',{class:'work',id:'p2-play'},
      h('div',{class:'card'},
        h('div',{class:'bar'},
          select('Board',[['Exp1_N30','30 squares'],['Exp2_N50','50 squares'],['Exp3_N100','100 squares'],['Hack_N50','50 squares with a reward loop'],['Custom','Custom']],st.name,v=>{st.name=v;custom.hidden=v!=='Custom';load()}),
          h('label',{},route,'Show shortest route')),
        custom,
        h('div',{class:'bar'}, seg([['random','Random'],['q','Trained'],['bfs','Shortest (BFS)'],['vi','Value iteration'],['manual','You']],st.policy,v=>{st.policy=v;reset(); if(v==='q'&&!q&&B)train();},'Who picks the dice')),
        boardBox, say, h('div',{class:'bar'},bPlay,bStep,bBack,bReset,dice)),
      h('div',{},
        h('div',{class:'card'},facts,hist),
        h('div',{class:'card'},h('h2',{text:'Train it live'}),h('p',{text:'Runs the tabular training code from the project on the board shown.'}),
          h('div',{class:'bar'},select('Algorithm',[['QLearning','Q-learning'],['SARSA','SARSA']],algo,v=>algo=v),epSel,bTrain),trainOut))),
    h('div',{class:'card',id:'p2-compare'},h('h2',{text:'Five algorithms compared'}),h('div',{class:'bar'},seg(Object.entries(METRICS).map(([k,v])=>[k,v[0]]),metric,v=>{metric=v;compare()},'Metric')),cmpWhat,cmpBox),
    h('div',{class:'card'},h('h2',{text:'Saved training curves'}),h('p',{text:'Mean of 3 seeds with a rolling average. The band is one standard deviation.'}),
      h('div',{class:'bar'},
        seg([['Exp1_N30','30'],['Exp2_N50','50'],['Exp3_N100','100']],cv.cfg,v=>{cv.cfg=v;curves()},'Board size'),
        seg([['lengths','Moves'],['returns','Reward'],['successes','Success']],cv.key,v=>{cv.key=v;curves()},'Metric'),
        slider('Rolling window',10,500,10,cv.win,v=>{cv.win=v;curves()}),
        h('label',{},h('input',{type:'checkbox',checked:true,onchange:e=>{cv.logx=e.target.checked?'1':'0';curves()}}),'Log episode axis')), algoBar, curveBox),
    h('div',{class:'card'},h('h2',{text:'Final results'}),h('p',{text:'Greedy evaluation, 3 seeds per board and algorithm.'}),
      table(['Board','Algorithm','BFS optimum','Greedy moves','Return','Optimal seeds','Episodes to converge','Train seconds'],main)),
    h('div',{class:'card',id:'p2-graphs'},h('h2',{text:'Key graphs'}),h('p',{text:'From the saved run. Click to enlarge.'}),
      keyFigures(['moves_vs_episodes.png','success_vs_env_steps.png','qlearning_vs_sarsa.png','boards.png'].filter(f=>R.figures.includes(f)).map(f=>[f,niceName(f)]))),
    h('div',{class:'card',id:'p2-challenges'},h('h2',{text:'The six challenges'}),h('div',{class:'bar'},seg(Object.entries(CH).map(([k,v])=>[k,v[0]]),'random',challenge,'Challenge')),chWhat,chBox),
    h('div',{class:'card'},h('h2',{text:'Saved figures'}),figures(R.figures.map(f=>[f,niceName(f)])))
  );
  challenge('random'); compare(); await Promise.all([load(),curves()]);
}
