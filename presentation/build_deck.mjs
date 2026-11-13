// Rebuilds the editable deck using the bundled @oai/artifact-tool runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const skill = process.env.MAB_PRESENTATION_SKILL || '/home/cinnoline/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11613/skills/presentations';
const python = process.env.MAB_RUNTIME_PYTHON || '/home/cinnoline/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
process.env.RUNTIME_NODE_MODULES ||= '/home/cinnoline/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const data = JSON.parse(await fs.readFile(path.join(root, 'results/final/experiments.json'), 'utf8'));
const script = await fs.readFile(path.join(root, 'presentation/script.md'), 'utf8');
const notes = script.split(/## Slide \d+[^\n]*\n/).slice(1).map(s=>s.trim());
const output = path.join(root, 'presentation');
const staging = path.join(root, 'build/presentation');
await fs.mkdir(staging, {recursive:true});
const deck = Presentation.create({slideSize:{width:1280,height:720}});
const C = {ink:'#142D4E', blue:'#0072B2', green:'#009E73', orange:'#D55E00', purple:'#A676B6', mute:'#526578'};
const font = 'Noto Sans';
deck.theme.defaultFont = font;
// Excel stores at most 15 significant digits. Six decimal places preserve the
// reported precision while avoiding a false claim of exact binary-float storage.
const rounded = x => Number(x.toFixed(6));

function text(s, str, x, y, w, h, size=28, color=C.ink, bold=false) {
  const box=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  box.text=str;
  box.text.style={typeface:font,fontSize:size,color,bold,verticalAlignment:'middle'};
  return box;
}
function slide(title, number) {
  const s=deck.slides.add(); s.background.fill='#FFFFFF';
  text(s,title,64,38,1150,86,42,C.ink,true);
  text(s,`${number} / 6`,1130,675,90,25,18,C.mute);
  s.speakerNotes.text=notes[number-1]+'\n\nSources: Sutton & Barto (2018), Ch. 2; Auer et al. (2002), DOI 10.1023/A:1013689704352; Lattimore & Szepesvari (2020), Ch. 4-7; Russo et al. (2018), DOI 10.1561/2200000070. Experiment data: results/final/experiments.json, master seed 20182760. Mean curves use 512 independent runs. Statistical intervals are in the reports. All values are from executed simulations.';
  return s;
}
function chartStyle(chart, xlabel, ylabel) {
  chart.xAxis={title:{text:xlabel,textStyle:{typeface:font,fontSize:22}},textStyle:{typeface:font,fontSize:20,fill:C.mute},numberFormatCode:'0.##',majorGridlines:null};
  chart.yAxis={title:{text:ylabel,textStyle:{typeface:font,fontSize:22}},textStyle:{typeface:font,fontSize:20,fill:C.mute},majorGridlines:{fill:'#DDE4EB',width:1},numberFormatCode:'0.##',min:0};
  chart.legend={position:'bottom',overlay:false,textStyle:{typeface:font,fontSize:20}};
  chart.chartFill='#FFFFFF'; chart.plotAreaFill='#FFFFFF';
}

let s=slide('Multi-Armed Bandits',1);
text(s,'Exploration, Exploitation,\nand Regret',64,180,1100,180,62,C.ink,true);
text(s,'Learning unknown probabilities while earning rewards',68,405,1080,75,31,C.mute);
text(s,'ESTR2018  Probability for Engineers',68,572,1040,55,25,C.blue);

s=slide('Five exploration strategies',2);
text(s,'Fixed ε-greedy',65,165,420,45,29,C.orange,true);
text(s,'Explore a fixed fraction ε of the time',65,210,1100,42,27);
text(s,'Decreasing ε-greedy',65,280,500,45,29,C.purple,true);
text(s,'ε(t) = min(1, cK/t)',650,280,540,45,30);
text(s,'UCB1: confidence optimism',65,360,560,45,29,C.blue,true);
text(s,'mean estimate + √(2 ln t / N)',650,360,560,45,29);
text(s,'Thompson Sampling',65,445,540,45,29,C.green,true);
text(s,'Sample means from Beta posteriors',650,445,560,45,27);
text(s,'Posterior: Beta(α + successes, β + failures)',65,515,1140,55,29,C.green);
text(s,'Random selection supplies the reference baseline',65,610,1100,45,25,C.mute);

s=slide('Regret changes with the horizon',3);
const selections=[['Fixed epsilon=0.10','Fixed ε=0.10',C.orange],['Decreasing epsilon (c=10)','Decreasing ε',C.purple],['UCB1','UCB1',C.blue],['Thompson Sampling','Thompson',C.green]];
const ch=s.charts.add('scatter',{position:{left:50,top:145,width:1160,height:420},hasLegend:true,scatterOptions:{style:'line'},series:selections.map(([name,label,color])=>{
 const r=data.main[name]; const ix=r.rounds.map((t,i)=>[t,i]).filter(([t,i])=>t>=100 && (i%2===0 || t===30000));
 return {name:label,smooth:false,xValues:ix.map(([t])=>t),values:ix.map(([,i])=>rounded(r.curves.regret.mean[i])),line:{fill:color,width:3},marker:{symbol:'none'}};
})});
chartStyle(ch,'Decisions','Mean cumulative pseudo-regret');
ch.xAxis={majorUnit:5000,numberFormatCode:'#,##0'};
ch.yAxis={numberFormatCode:'0'};
text(s,'At 30,000 decisions: Thompson 49.1   UCB1 263.3   Fixed ε 480.4',68,585,1140,44,26,C.ink,true);
text(s,'512 independent runs. Means (0.6, 0.5, 0.4, 0.3). Intervals in report.',68,635,1120,33,22,C.mute);

s=slide('Smaller gaps make identification harder',4);
const gaps=Object.keys(data.gap).map(Number);
for(const [j,metric,ylabel] of [[0,'late_optimal','Late optimal-arm fraction'],[1,'regret','Mean cumulative pseudo-regret']]) {
 const chart=s.charts.add('scatter',{position:{left:38+j*615,top:160,width:600,height:400},hasLegend:true,scatterOptions:{style:'lineWithMarkers'},series:[['UCB1',C.blue],['Thompson Sampling',C.green]].map(([name,color])=>({name:name==='Thompson Sampling'?'Thompson':name,smooth:false,xValues:gaps,values:gaps.map(g=>rounded(data.gap[String(g)][name].final[metric].mean)),line:{fill:color,width:3},marker:{symbol:'circle',size:7,fill:color}}))});
 chartStyle(chart,'Gap between two arms',ylabel);
 if(j===0)chart.yAxis={min:0.6,max:1,numberFormatCode:'0.00'};
}
text(s,'More errors can cost less: regret = gap × suboptimal selections',65,585,1150,56,29,C.ink,true);
text(s,'Two-arm means 0.5 ± gap/2. 15,000 decisions. 512 independent runs.',65,642,1120,32,22,C.mute);

s=slide('Hoeffding concentration in direct samples',5);
const cc=data.concentration.filter(r=>r.n<=200);
const chart=s.charts.add('scatter',{position:{left:45,top:157,width:790,height:430},hasLegend:true,scatterOptions:{style:'lineWithMarkers'},series:[['empirical','Monte Carlo',C.blue],['exact','Exact binomial',C.green],['hoeffding','Hoeffding bound',C.orange]].map(([key,label,color])=>({name:label,smooth:false,xValues:cc.map(r=>r.n),values:cc.map(r=>rounded(r[key])),line:{fill:color,width:3},marker:{symbol:'circle',size:6,fill:color}}))});
chartStyle(chart,'Fixed sample size n','P(|sample mean − 0.5| ≥ 0.1)');
text(s,'At n = 100',880,185,340,60,30,C.ink,true);
text(s,'Empirical\n0.05634',880,265,300,95,31,C.blue,true);
text(s,'Hoeffding bound\n0.27067',880,395,325,100,31,C.orange,true);
text(s,'100,000 independent samples at each n. Fixed sample sizes, separate from bandit decisions.',65,610,1140,65,23,C.mute);

s=slide('Conclusions and scope',6);
text(s,'Uncertainty changes exploration',65,160,1120,65,37,C.ink,true);
text(s,'Confidence optimism and posterior sampling allocate evidence differently',65,230,1110,70,29,C.mute);
text(s,'Identification and regret measure different costs',65,345,1135,65,37,C.ink,true);
text(s,'Small gaps mean harder decisions and cheaper mistakes',65,415,1110,60,29,C.mute);
text(s,'Reproducible evidence, finite scope',65,525,1130,60,33,C.blue,true);
text(s,'Six experiments. Stationary Bernoulli rewards. No asymptotic proof from finite curves.',65,590,1110,65,25,C.mute);

for(let i=0;i<deck.slides.items.length;i++) {
 const png=await deck.export({slide:deck.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(staging,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(staging,'candidate.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidate);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const verifiedPath=path.join(output,'bandits_presentation_v2.pptx');
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:verifiedPath,
 pythonExecutable:python,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],
 explicitTotalSlideCount:6,requiredNativeChartOwnerSlides:[3,4,5],fontPolicy:{basis:'design',families:[font]},
 materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,receiptPath:path.join(staging,`validation-${Date.now()}.json`)});
await fs.copyFile(verifiedPath,path.join(output,'bandits_presentation.pptx'));
await fs.rename(verifiedPath,path.join(staging,'verified.pptx'));
console.log('Validated six slides with editable charts and explicit straight-line interpolation.');
