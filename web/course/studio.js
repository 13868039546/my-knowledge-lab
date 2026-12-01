/* UI 只调用 project/core.js 中的算法；无预设指标。 */
'use strict';
const $=id=>document.getElementById(id), K=KR, raw=window.DDXPLUS, data=K.decode(raw);
const names=Object.fromEntries(raw.diseases.map(d=>[d.k,d.n]));
const featureNames=Object.fromEntries(data.features.map(f=>[f.k,f.n]));
const state={mode:'bn',evidence:{},age:40,sex:'男',selected:null,step:0,alpha:1,depth:4,minLeaf:8,order:'forward',focus:null,fullTree:false,fitTree:true,filter:'all',evaluation:null};
let model,tree,bn,dt,trainMs=0,inferMs=0,dtMs=0;
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=p=>p>0&&p<0.0005?'<0.1%':p<1&&p>0.9995?'>99.9%':(p*100).toFixed(1)+'%';
const valueName=v=>v===1||v==='1'?'是':v===0||v==='0'?'否':v??'?';
const evidenceTone = value => value === 1 || value === '1' ? 'yes'
  : value === 0 || value === '0' ? 'no' : value === undefined || value === '未知' ? 'unknown' : 'neutral';
const answerLabel = value => evidenceTone(value) === 'unknown' ? '不知道' : valueName(value);
function setEvidence(feature, value) {
  if (value === undefined) delete state.evidence[feature];
  else state.evidence[feature] = value;
  state.selected = null;
}
const ms=n=>n.toFixed(2)+' ms';
function train(){model=K.estimateBN(data.train,data.features,data.labels,state.alpha);K.validate(model);const t=performance.now();tree=K.buildTree(data.train,data.features.map(f=>f.k),{maxDepth:state.depth,minLeaf:state.minLeaf});trainMs=performance.now()-t;state.focus=null;state.evaluation=null;}
function xCurrent(){const x={...state.evidence};if(state.age!==null)x.age=state.age<18?'未成年':state.age<40?'18–39':state.age<65?'40–64':'65+';if(state.sex!=='未知')x.sex=state.sex;return x;}
function inferCurrent(){const hidden=model.nodes.map(n=>n.id).filter(v=>v!=='Disease'&&!(v in state.evidence));if(state.order==='reverse')hidden.reverse();let t=performance.now();bn=K.infer(model,'Disease',state.evidence,hidden);inferMs=performance.now()-t;t=performance.now();dt=K.predict(tree,xCurrent());dtMs=performance.now()-t;}
// 挑选用于解释的病例；正式指标仍在全部留出集上计算，不能用挑选病例的准确率代替。
function selectCases(){
 const pool=data.test.map(r=>{const result=K.infer(model,'Disease',Object.fromEntries(raw.features.map(f=>[f.k,r.x[f.k]])));return {patient:r,gap:result.posterior[0].p-result.posterior[1].p,positive:raw.features.filter(f=>r.x[f.k]).length};});
 const used=new Set(),chosen=[];
 function take(list,tag,n){for(const c of list){if(used.has(c.patient.id))continue;chosen.push({...c,tag});used.add(c.patient.id);if(--n===0)break;}}
 for(const y of data.labels.slice(0,4))take(pool.filter(c=>c.patient.y===y).sort((a,b)=>b.gap-a.gap),'典型',1);
 take(pool.slice().sort((a,b)=>a.positive-b.positive),'非典型',3);
 take(pool.slice().sort((a,b)=>a.gap-b.gap),'混淆',3);
 return chosen;
}
train();const cases=selectCases();
function caseButtons(){ $('cases').innerHTML=cases.map((c,i)=>state.filter==='all'||c.tag===state.filter?`<button class="case-button ${state.selected===i?'active':''}" data-case="${i}"><span>病例 ${String(i+1).padStart(2,'0')}<small>${c.patient.age} 岁 · ${esc(c.patient.x.sex)} · ${c.positive} 项阳性</small></span><span class="tag">${c.tag}</span></button>`:'').join('');
 $('cases').querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>loadCase(+b.dataset.case));}
function loadCase(i){state.selected=i;const p=cases[i].patient;state.evidence=Object.fromEntries(raw.features.map(f=>[f.k,p.x[f.k]]));state.age=p.age;state.sex=p.x.sex;state.step=0;state.focus=null;render();}
function inputUI(){caseButtons();$('age').value=state.age??'';$('sex').value=state.sex;$('case-title').textContent=state.selected===null?'自定义病例 · 无金标准':'病例 '+String(state.selected+1).padStart(2,'0')+' · '+cases[state.selected].patient.id;
 $('input-context').innerHTML=`已观测 ${Object.keys(state.evidence).length}/16 项。年龄、性别供决策树使用，当前贝叶斯网络不使用人口学特征。<br><button class="quiet" id="positive-only">将阴性改为未观测 →</button>`;
 $('positive-only').onclick=()=>{for(const k in state.evidence)if(state.evidence[k]===0)delete state.evidence[k];state.step=0;state.focus=null;render();};
 $('ev-count').textContent=`${Object.keys(state.evidence).length}/16`;
 $('evidence').innerHTML=raw.features.map(f=>`<div class="ev-row"><span>${esc(f.n)}</span><div class="tri">${[1,0,undefined].map(v=>`<button data-f="${f.k}" data-v="${v}" class="answer ${evidenceTone(v)}" aria-pressed="${state.evidence[f.k]===v}" aria-label="${esc(f.n)} ${answerLabel(v)}">${answerLabel(v)}</button>`).join('')}</div></div>`).join('');
 $('evidence').querySelectorAll('button').forEach(b=>b.onclick=()=>{setEvidence(b.dataset.f,b.dataset.v==='undefined'?undefined:Number(b.dataset.v));state.step=0;state.focus=null;render();});
}
function svgNode(x,y,w,title,sub,cls='',attrs=''){return `<g class="node ${cls}" ${attrs} transform="translate(${x-w/2},${y-26})"><rect width="${w}" height="52" rx="10"/><text x="${w/2}" y="22" text-anchor="middle">${esc(title)}</text><text class="subtext" x="${w/2}" y="40" text-anchor="middle">${esc(sub)}</text></g>`;}
function bnGraph(){
 const focus=bnSteps()[state.step]?.variable;let edges='',nodes='';
 raw.features.forEach((f,i)=>{const row=i<8?Math.floor(i/4):Math.floor((i-8)/4)+2,col=i%4,x=125+col*245,y=[50,135,390,475][row];edges+=`<path class="edge ${focus===f.k?'path':''}" marker-end="url(#arrow)" d="M492 258 Q${x} 258 ${x} ${y<258?y+26:y-26}"/>`;const v=state.evidence[f.k];nodes+=svgNode(x,y,196,f.n,(f.type==='risk'?'风险因素':'症状')+' · '+answerLabel(v),`${evidenceTone(v)} ${focus===f.k?'focus':''}`,`data-feature="${f.k}" tabindex="0" role="button" aria-label="切换${f.n}的证据状态"`);});
 $('visual').innerHTML=`<svg viewBox="0 0 990 525" role="group" aria-label="17节点贝叶斯网络；疾病类别指向16个观测特征"><defs><marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="#a9b2c6"/></marker></defs>${edges}${nodes}${svgNode(492,258,240,'疾病类别 Disease','5 个互斥类别 · 先验 → 后验','root')}</svg>`;
 $('visual').querySelectorAll('[data-feature]').forEach(g=>{const act=()=>{const f=g.dataset.feature;state.evidence[f]===undefined?state.evidence[f]=1:state.evidence[f]===1?state.evidence[f]=0:delete state.evidence[f];state.selected=null;state.step=0;state.focus=null;render();};g.onclick=act;g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();act();}};});
 $('visual-caption').textContent='点击任一节点循环切换「不知道 → 是 → 否」。边表示条件依赖；风险因素作为观测特征建模，箭头不代表医学因果。';
}
function treeGraph() {
  const path = [tree];
  for (const split of dt.path) {
    if (split.fallback) break;
    path.push(path.at(-1).children[split.value]);
  }
  const onPath = new Set(path);
  const root = state.fullTree ? tree : state.focus || path[Math.min(state.step, path.length - 1)];
  const browsing = !state.fullTree && state.focus !== null;
  const current = xCurrent()[root.feature];
  const editable = raw.features.some(feature => feature.k === root.feature);
  const terminal = state.step === dt.path.length;
  const canAdvance = !browsing && !terminal;
  const nextNode = path[state.step + 1];
  const missingBranch = !nextNode && canAdvance;
  const title = root.children ? featureNames[root.feature] : names[root.label];

  const controls = `<div class="tree-toolbar">
    <button id="tree-first" class="focus-back" ${!state.step && !browsing ? 'disabled' : ''}>回到根节点</button>
    <button id="tree-full" class="focus-back" aria-pressed="${state.fullTree}">${state.fullTree ? '返回逐步视图' : '展开整棵树'}</button>
  </div>`;
  let content;
  if (state.fullTree) {
    let leaf = 0;
    let maxDepth = 0;
    const nodes = [], edges = [];
    function place(node, depth) {
      maxDepth = Math.max(maxDepth, depth);
      const y = 34 + depth * 108;
      const children = node.children ? Object.entries(node.children).map(([value, child]) => [value, child, place(child, depth + 1)]) : [];
      const x = children.length ? children.reduce((sum, [, , point]) => sum + point.x, 0) / children.length : 92 + leaf++ * 184;
      for (const [value, child, point] of children) {
        const tone = evidenceTone(value);
        const active = onPath.has(node) && onPath.has(child);
        edges.push(`<path class="full-edge ${tone} ${active ? 'chosen' : ''}" d="M${x} ${y+26} C${x} ${y+53} ${point.x} ${point.y-53} ${point.x} ${point.y-26}"/>
          <text class="branch-label ${tone}" x="${(x+point.x)/2}" y="${y+58}" text-anchor="middle">${esc(answerLabel(value))}</text>`);
      }
      nodes.push(svgNode(x, y, 158, node.children ? featureNames[node.feature] : names[node.label],
        `训练样本 ${node.n} 条`, `full-node ${onPath.has(node) ? 'path' : ''}`));
      return {x, y};
    }
    place(tree, 0);
    const width = leaf * 184;
    const height = 70 + maxDepth * 108;
    content = `<p class="tree-instruction">整棵树共有 ${nodes.length} 个节点。紫色节点和加粗连线标出当前病例的路径。可切换全览和原尺寸查看。</p><button id="tree-zoom" class="focus-back">${state.fitTree ? '放大查看节点' : '缩小至全览'}</button>
      <div class="tree-scroll ${state.fitTree ? 'fit-tree' : ''}" tabindex="0" role="region" aria-label="整棵决策树，可滚动">
        <svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="完整决策树，共 ${nodes.length} 个节点">${edges.join('')}${nodes.join('')}</svg>
      </div>`;
  } else {
    const branches = Object.entries(root.children || {});
    const prompt = browsing ? '正在查看分支结构，病例答案保持原样。'
      : terminal ? (dt.fallback ? '当前证据无法继续分支，使用此节点的多数类别。' : '已到达叶节点，读取分类结果。')
      : '先看当前病例的答案，再点“沿此分支继续”。也可以改答案，观察分类如何变化。';
    content = `<p class="tree-instruction">${prompt}</p>
      <div class="tree-question">
        <h3>${esc(title)}</h3>
        <p>训练样本 ${root.n} 条${root.children ? ' · 信息增益 ' + root.gain.toFixed(3) : ''}</p>
        ${!browsing && root.children ? `<span>病例答案</span>
          ${editable ? [1, 0, undefined].map(value => `<button class="answer ${evidenceTone(value)}" data-answer="${value}" aria-pressed="${current === value}">${answerLabel(value)}</button>`).join(' ') : `<b>${esc(answerLabel(current))}</b>`}` : ''}
      </div>
      ${branches.length ? `<div class="tree-branches">${branches.map(([value, child], i) => `<div class="tree-branch ${evidenceTone(value)} ${child===nextNode && canAdvance ? 'chosen' : ''}">
        <span class="branch-tag">${esc(answerLabel(value))}${child===nextNode && canAdvance ? ' · 病例走这里' : ''}</span>
        <b>${esc(child.children ? featureNames[child.feature] : names[child.label])}</b>
        <button class="focus-back" data-branch="${i}">${child===nextNode && canAdvance ? '沿此分支继续 →' : '查看分支 ↗'}</button>
      </div>`).join('')}</div>` : ''}
      ${missingBranch ? '<button id="tree-fallback" class="focus-back unknown">没有可走的分支，查看回退结果 →</button>' : ''}
      ${browsing ? '<button id="tree-resume" class="focus-back">回到病例路径</button>' : ''}
      ${terminal && !browsing ? `<p class="tree-outcome">分类结果 <b>${esc(names[dt.label])}</b> · 多数类比例 ${esc(pct(dt.confidence))}</p>` : ''}`;
  }

  $('visual').innerHTML = `<div class="tree-view">${controls}${content}</div>`;
  $('visual-caption').textContent = state.fullTree ? '' : '“查看分支”只浏览树的结构。修改“病例答案”会重新计算预测。';
  const repaint = () => { renderTrace(); renderModel(); };
  $('tree-full').onclick = () => {
    state.fullTree = !state.fullTree;
    state.focus = null;
    repaint();
    $('tree-full').focus();
    const scroll = $('visual').querySelector('.tree-scroll');
    if (scroll) scroll.scrollLeft = (scroll.scrollWidth - scroll.clientWidth) / 2;
  };
  $('tree-first').onclick = () => { state.step = 0; state.focus = null; repaint(); };
  $('visual').querySelectorAll('[data-answer]').forEach(button => {
    button.onclick = () => {
      const value = button.dataset.answer === 'undefined' ? undefined : Number(button.dataset.answer);
      if (value !== current) {
        setEvidence(root.feature, value);
        if (terminal && dt.fallback) state.step--;
        render();
        $('visual').querySelector(`[data-answer="${value}"]`)?.focus();
      }
    };
  });
  $('visual').querySelectorAll('[data-branch]').forEach(button => {
    button.onclick = () => {
      const child = Object.values(root.children)[Number(button.dataset.branch)];
      if (child === nextNode && canAdvance) state.step++;
      else state.focus = child;
      repaint();
      $('visual').querySelector('[aria-pressed="true"][data-answer], #tree-fallback, #tree-resume, #tree-first')?.focus();
    };
  });
  if ($('tree-zoom')) $('tree-zoom').onclick = () => {
    state.fitTree = !state.fitTree;
    repaint();
    $('tree-zoom').focus();
    const scroll = $('visual').querySelector('.tree-scroll');
    scroll.scrollLeft = (scroll.scrollWidth - scroll.clientWidth) / 2;
  };
  if ($('tree-fallback')) $('tree-fallback').onclick = () => { state.step++; repaint(); $('tree-first').focus(); };
  if ($('tree-resume')) $('tree-resume').onclick = () => { state.focus = null; repaint(); };
}
function compareGraph(){const fields=[['知识从哪来','训练频数 → CPT','训练样本 → 树'],['当前结论',names[bn.posterior[0].value]+' '+pct(bn.posterior[0].p),names[dt.label]],['如何解释','证据约束后的因子运算',dt.path.length+' 条判定条件'],['未知特征','求和消去，保留不确定性',dt.fallback?'停在当前节点并回退多数类':'路径未遇未知值'],['年龄与性别','当前模型不使用','年龄分箱 + 性别'],['结果含义','模型下的条件概率','节点的训练样本频率']];$('visual').innerHTML=`<div class="compare-model"><div class="compare-row compare-header"><span>同一份输入</span><div>贝叶斯网络</div><div>决策树</div></div>${fields.map(r=>`<div class="compare-row"><span>${r[0]}</span><div>${esc(r[1])}</div><div>${esc(r[2])}</div></div>`).join('')}</div>`;$('visual-caption').textContent='这两种模型采用不同假设和特征集合，结论不必一致。比较时请记录观测策略、模型参数和特征范围。';}
function bnSteps(){const s=[{title:'01 限制证据，保留未知',text:`固定 ${Object.keys(state.evidence).length} 个观测变量的取值，只保留与证据一致的 CPT 行。未观测不等于“没有症状”。`,data:state.evidence}];for(const t of bn.trace)s.push({title:'消去 '+featureNames[t.variable],variable:t.variable,text:`取出包含该变量的 ${t.inputScopes.length} 个因子，相乘得到 ${t.productRows} 行；再按剩余变量分组，对 ${featureNames[t.variable]} 求和，得到 ${t.result.rows.length} 行。`,data:t});s.push({title:'合并剩余因子，得到未归一化分数',text:'对每个疾病取先验概率，乘入全部观测的似然。未知叶节点已被精确求和消去，不能偷偷填成 0。',data:{scores:bn.posterior.map(r=>({disease:names[r.value],raw:r.p*bn.z})),z:bn.z}});s.push({title:'归一化，读取疾病后验',text:`将每个分数除以 z = ${bn.z.toExponential(5)}。黑色短线标出训练先验，彩色条表示当前后验。概率最高不等于已经确诊。`,data:bn.posterior});return s;}
function dtSteps(){const steps=[];for(const p of dt.path)steps.push({title:'判定 '+featureNames[p.feature],text:`当前值：${answerLabel(p.value)}。${p.fallback?'该值未观测或训练中未出现，停在当前节点，使用当前节点多数类别，并明确记录回退。':'沿对应分支向下一层。'}`,data:p});steps.push({title:dt.fallback?'回退到当前节点的多数类别':'抵达叶节点，提取规则',text:`结论：${names[dt.label]}。当前节点覆盖 ${dt.node.n} 条训练样本，类别分布如下；多数类比例 ${pct(dt.confidence)}。`,data:{rule:ruleText({if:dt.path,then:dt.label}),distribution:dt.node.counts,fallback:dt.fallback}});return steps;}
function ruleText(r){return 'IF '+(r.if.length?r.if.map(s=>featureNames[s.feature]+' = '+valueName(s.value)).join(' AND '):'TRUE')+' THEN '+names[r.then];}
function renderTrace(){const steps=state.mode==='dt'?dtSteps():bnSteps();state.step=Math.max(0,Math.min(state.step,steps.length-1));const step=steps[state.step];$('trace').innerHTML=`<strong>${esc(step.title)}</strong><p>${esc(step.text)}</p>`;$('trace-data').textContent=JSON.stringify(step.data,null,2);$('step-count').textContent=`${state.step+1} / ${steps.length}`;$('prev').disabled=state.step===0;$('next').disabled=state.step===steps.length-1;$('progress').innerHTML=steps.map((s,i)=>`<i class="${i<=state.step?'done':''}"></i>`).join('');$('trace-title').textContent=state.mode==='dt'?'沿规则走到结论':'从证据到后验';$('code-link').href='tutorial.html#'+(state.mode==='dt'?'dt-predict':'bn-infer');}
function renderModel(){if(state.mode==='bn')bnGraph();else if(state.mode==='dt')treeGraph();else compareGraph();}
function renderResults(){const isDT=state.mode==='dt';$('result-title').textContent=isDT?'当前类别与节点分布':'疾病后验分布';const pri=model.nodes[0].cpt;
 $('results').innerHTML=isDT?`<div class="prediction">${names[dt.label]}</div><p class="distribution">${dt.fallback?'遇到未知值，使用当前节点多数类':'沿路径到达叶节点'} · 样本数 ${dt.node.n}</p>${data.labels.map(y=>`<div class="posterior-row"><div class="label"><span>${names[y]}</span><b>${dt.node.counts[y]||0}</b></div><div class="track"><i style="width:${100*(dt.node.counts[y]||0)/dt.node.n}%"></i></div></div>`).join('')}`:bn.posterior.map(r=>`<div class="posterior-row"><div class="label"><span>${names[r.value]}</span><b>${pct(r.p)}</b></div><div class="track"><i style="width:${r.p*100}%"></i><i class="prior" title="先验 ${pct(pri.find(p=>p.value===r.value).p)}" style="left:${pri.find(p=>p.value===r.value).p*100}%"></i></div></div>`).join('')+'<p class="bn-note">短线 = 训练先验 · 彩条 = 当前后验</p>';
 const gold=state.selected===null?null:cases[state.selected].patient.y,pred=isDT?dt.label:bn.posterior[0].value;
 $('gold').innerHTML=gold?`测试标签：<b>${names[gold]}</b><br><span class="${gold===pred?'good':'bad'}">当前 Top-1 ${gold===pred?'匹配':'不匹配'}金标准</span> · 标签未参与推理`:'自定义输入，没有金标准。';
 $('runtime').textContent=isDT?`训练 ${ms(trainMs)} · 当前推理 ${ms(dtMs)}`:`当前精确推理 ${ms(inferMs)} · z=${bn.z.toExponential(2)}`;
 $('model-stats').innerHTML=isDT?`<div class="stat-grid"><div><b>${K.size(tree).nodes}</b><small>树节点</small></div><div><b>${K.size(tree).leaves}</b><small>叶节点</small></div><div><b>${K.size(tree).depth}</b><small>实际深度</small></div><div><b>${dt.path.length}</b><small>当前路径条件</small></div></div>`:`<div class="stat-grid"><div><b>${model.nodes.length}</b><small>网络节点</small></div><div><b>${bn.order.length}</b><small>待消元变量</small></div><div><b>${bn.peak}</b><small>峰值因子行数</small></div><div><b>${Object.keys(state.evidence).length}</b><small>已观测证据</small></div></div>`;
 $('bn-config').hidden=isDT;$('dt-config').hidden=!isDT;
}
function showEvaluation(){const e=state.evaluation;if(!e){$('eval-summary').textContent='点击运行，得到病例级对照、混淆矩阵与剪枝前后结果。参数变化后需要重新评估。';$('case-table').innerHTML='';return;}
 $('eval-summary').innerHTML=`<div class="metric-row"><div><b>${pct(e.bn.accuracy)}</b><span>贝叶斯 Top-1 · ${ms(e.bnMs)}</span></div><div><b>${pct(e.dt.accuracy)}</b><span>剪枝树准确率 · ${ms(e.dtMs)}</span></div><div><b>${pct(e.unpruned.accuracy)}</b><span>不设深度与叶样本约束的树 · ${e.unprunedSize.nodes} 节点</span></div><div><b>${K.size(tree).nodes}</b><span>当前预剪枝树节点</span></div></div><p class="muted">此处使用完整 0/1 测试特征。未剪枝基线保留纯度与零增益停止条件；仅用于比较。测试集只汇报结果，调参需另留验证集。</p><div class="table-scroll"><table><caption>决策树混淆矩阵 · 行为真实类别，列为预测类别</caption><tr><th>真实 / 预测</th>${data.labels.map(y=>`<th>${names[y]}</th>`).join('')}</tr>${e.dt.matrix.map((row,i)=>`<tr><th>${names[data.labels[i]]}</th>${row.map((v,j)=>`<td class="${i===j?'good':''}">${v}</td>`).join('')}</tr>`).join('')}</table></div>`;
 $('case-table').innerHTML=`<table><caption>10 个教学病例对照 · 展开结果查看完整概率排序和判定路径</caption><tr><th>病例 / 类型</th><th>金标准</th><th>贝叶斯后验排序</th><th>推理耗时</th><th>决策树与规则</th><th>推理耗时</th></tr>${e.teachingCases.map(c=>{const b=c.bn,d=c.dt;return `<tr><td>${c.id} · ${c.type}</td><td>${names[c.gold]}</td><td><details><summary class="${b.posterior[0].value===c.gold?'good':'bad'}">${names[b.posterior[0].value]} ${pct(b.posterior[0].p)}</summary>${b.posterior.map(r=>`<div>${names[r.value]} ${pct(r.p)}</div>`).join('')}</details></td><td>${ms(b.inferenceMs)}</td><td><details><summary class="${d.label===c.gold?'good':'bad'}">${names[d.label]}</summary><div style="white-space:normal;min-width:240px">${esc(ruleText({if:d.path,then:d.label}))}<br>叶内比例 ${pct(d.confidence)} · n=${d.node.n}</div></details></td><td>${ms(d.inferenceMs)}</td></tr>`;}).join('')}</table>`;
}
function runEvaluation(){const button=$('evaluate');button.disabled=true;button.textContent='本地计算中…';setTimeout(()=>{try{let t=performance.now();const b=K.evaluate(data.test,data.labels,r=>K.infer(model,'Disease',Object.fromEntries(raw.features.map(f=>[f.k,r.x[f.k]]))).posterior[0].value),bnMs=performance.now()-t;t=performance.now();const d=K.evaluate(data.test,data.labels,r=>K.predict(tree,r.x).label),dtMs=performance.now()-t;const unpruned=K.buildTree(data.train,data.features.map(f=>f.k),{maxDepth:Infinity,minLeaf:1});const teachingCases=cases.map(c=>{const r=c.patient;let start=performance.now();const b=K.infer(model,'Disease',Object.fromEntries(raw.features.map(f=>[f.k,r.x[f.k]]))),btime=performance.now()-start;start=performance.now();const d=K.predict(tree,r.x),dtime=performance.now()-start;return {id:r.id,type:c.tag,gold:r.y,bn:{...b,inferenceMs:btime},dt:{...d,inferenceMs:dtime}};});state.evaluation={teachingCases,bn:b,dt:d,bnMs,dtMs,unpruned:K.evaluate(data.test,data.labels,r=>K.predict(unpruned,r.x).label),unprunedSize:K.size(unpruned)};showEvaluation();}catch(e){showError(e);}finally{button.disabled=false;button.textContent='重新运行 1,000 例评估';}},30);}
function renderRules(){const rs=K.rules(tree);$('rule-table').innerHTML=`<table><tr><th>IF–THEN 规则</th><th>覆盖训练样本</th><th>叶内多数类比例</th><th>类别分布</th></tr>${rs.map(r=>`<tr><td>${esc(ruleText(r))}</td><td>${r.n}</td><td>${pct(r.confidence)}</td><td>${esc(JSON.stringify(r.distribution))}</td></tr>`).join('')}</table>`;}
function showError(e){$('error').hidden=false;$('error').textContent=e.message;}
function render(){try{$('error').hidden=true;inferCurrent();document.body.dataset.mode=state.mode;document.querySelectorAll('[data-mode]').forEach(b=>{b.classList.toggle('active',b.dataset.mode===state.mode);b.setAttribute('aria-selected',String(b.dataset.mode===state.mode));});$('visual-title').textContent=state.mode==='bn'?'证据改变了什么？':state.mode==='dt'?'跟着病例走决策树':'同一份病例，两种表达';$('visual-eyebrow').textContent=state.mode==='bn'?'MODEL / 17 NODES':state.mode==='dt'?'MODEL / ID3 + PRE-PRUNING':'COMPARE / 相同输入';inputUI();renderTrace();renderModel();renderResults();renderRules();showEvaluation();}catch(e){showError(e);}}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{state.mode=b.dataset.mode;state.step=0;state.focus=null;render();});document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{state.filter=b.dataset.filter;document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===b));caseButtons();});
$('blank').onclick=()=>{state.evidence={};state.selected=null;state.age=null;state.sex='未知';state.step=0;state.focus=null;render();};
$('age').onchange=e=>{state.age=e.target.value===''?null:Math.max(0,Math.min(110,+e.target.value));state.selected=null;state.step=0;state.focus=null;render();};$('sex').onchange=e=>{state.sex=e.target.value;state.selected=null;state.step=0;state.focus=null;render();};
for(const [id,key,output] of [['alpha','alpha','alpha-value'],['depth','depth','depth-value'],['leaf','minLeaf','leaf-value']])$(id).onchange=e=>{state[key]=+e.target.value;$(output).textContent=e.target.value;train();state.step=0;state.focus=null;render();};$('order').onchange=e=>{state.order=e.target.value;state.step=0;state.focus=null;render();};
$('prev').onclick=()=>{state.step--;state.focus=null;renderTrace();renderModel();};$('next').onclick=()=>{state.step++;state.focus=null;renderTrace();renderModel();};$('reset-step').onclick=()=>{state.step=0;state.focus=null;renderTrace();renderModel();};$('evaluate').onclick=runEvaluation;
$('export').onclick=()=>{const payload={disclaimer:'本系统仅用于教学，不构成任何形式的医疗建议或临床决策依据。',dataset:{meta:raw.meta,provenance:'沿用仓库既有子集；原始患者ID、抽样脚本和种子未随该子集保留，不能据此独立证明官方split或逐条核对来源。'},parameters:{alpha:state.alpha,maxDepth:state.depth,minLeaf:state.minLeaf,ageBins:[18,40,65],evidencePolicy:'当前病例按evidence记录，整集评估用完整0/1'},input:{id:state.selected===null?null:cases[state.selected].patient.id,gold:state.selected===null?null:cases[state.selected].patient.y,evidence:state.evidence,age:state.age,sex:state.sex},bn:{model,...bn,inferenceMs:inferMs},dt:{tree,prediction:dt,rules:K.rules(tree),size:K.size(tree),trainingMs:trainMs,inferenceMs:dtMs},evaluation:state.evaluation};const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='knowledge-experiment.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('provenance').innerHTML='数据：沿用本仓库既有 DDXPlus 五分类教学子集（4,000 / 1,000）。原文件声明来自官方划分，但未保留原始患者 ID、抽样脚本与种子，本项目未独立复核逐条来源。病例类型按模型置信间隔与阳性项数挑选，属于教学标签。<a href="https://github.com/mila-iqia/ddxplus">原数据与许可</a> · <a href="tutorial.html#data">完整说明</a>';
loadCase(0);
