'use strict';

const canvas = document.getElementById('cy');
const legend = document.getElementById('legend');
const statusLine = document.getElementById('status');
const working = document.getElementById('working');
const tooltip = document.getElementById('tooltip');
const savedViews = new Map();
const hiddenKinds = new Set();
const instance = Date.now().toString(36)+Math.random().toString(36).slice(2);
let cy, signature = '', context = '', clickTimer, latestTap, layoutTask = 0, eventSeq = 0;

function send(type, data) {
  window.parent.postMessage({isStreamlitMessage:true,type,...data}, '*');
}

function emit(value) {
  send('streamlit:setComponentValue',{value:{...value,event_seq:instance+':'+(++eventSeq)},dataType:'json'});
}

function fit(elements) {
  if (!cy) return;
  const shown = elements && elements.length ? elements : cy.elements(':visible');
  if (!shown.length) return;
  cy.fit(shown,48);
  if (cy.zoom()>1.25) {
    cy.zoom(1.25);
    cy.center(shown);
  }
}

function remember() {
  if (!context || !cy) return;
  if (savedViews.size >= 12 && !savedViews.has(context)) savedViews.delete(savedViews.keys().next().value);
  savedViews.set(context,{pan:cy.pan(),zoom:cy.zoom(),
    positions:new Map(cy.nodes().map(node=>[node.id(),{...node.position()}]))});
}

function seed() {
  const components = cy.elements().components();
  const cols = Math.ceil(Math.sqrt(components.length));
  components.forEach((part,index)=>{
    const nodes = part.nodes().sort((a,b)=>b.degree()-a.degree()||a.id().localeCompare(b.id()));
    const center = {x:(index%cols)*190,y:Math.floor(index/cols)*150};
    nodes.forEach((node,n)=>{
      const radius = n ? 22+13*Math.sqrt(n) : 0;
      node.position({x:center.x+radius*Math.cos(2.399963*n),y:center.y+radius*Math.sin(2.399963*n)});
    });
  });
}

function layout(focusIds = []) {
  if (!cy) return;
  const request = ++layoutTask;
  working.hidden = false;
  requestAnimationFrame(()=>requestAnimationFrame(()=>{
    if (request!==layoutTask) return;
    seed();
    const animation = cy.layout({name:'cose',animate:false,fit:false,randomize:false,
      padding:30,componentSpacing:34,nodeRepulsion:node=>8500+node.data('weight')*160,
      idealEdgeLength:edge=>edge.data('indirect')?66:57, edgeElasticity:78,
      nodeOverlap:24,gravity:.55,numIter:480,initialTemp:115,coolingFactor:.95,minTemp:1});
    animation.one('layoutstop',()=>{
      const active = cy.collection(focusIds.map(id=>cy.getElementById(id)));
      const related = active.nodes().closedNeighborhood().union(active.edges()).union(active.edges().connectedNodes());
      fit(related.nodes().length>=3?related:undefined);
      working.hidden=true;
      remember();
    });
    animation.run();
  }));
}

function zoomBy(factor) {
  if (!cy) return;
  cy.zoom({level:Math.min(4,Math.max(.15,cy.zoom()*factor)),renderedPosition:{x:cy.width()/2,y:cy.height()/2}});
}

function showKinds() {
  cy.batch(()=>{
    cy.nodes().forEach(n=>n.toggleClass('filtered',hiddenKinds.has(n.data('display_kind'))));
    cy.edges().forEach(e=>e.toggleClass('filtered',e.source().hasClass('filtered')||e.target().hasClass('filtered')));
  });
}

function makeLegend(nodes) {
  const categories = new Map(nodes.map(n=>[n.data.display_kind,n.data.color]));
  legend.replaceChildren();
  for (const [label,color] of categories) {
    const button=document.createElement('button');
    const dot=document.createElement('span');
    dot.className='marker';
    dot.style.setProperty('--key',color);
    dot.setAttribute('aria-hidden','true');
    button.append(dot,document.createTextNode(label));
    button.setAttribute('aria-pressed',String(!hiddenKinds.has(label)));
    button.onclick=()=>{
      if (hiddenKinds.has(label)) hiddenKinds.delete(label);
      else hiddenKinds.add(label);
      button.setAttribute('aria-pressed',String(!hiddenKinds.has(label)));
      showKinds();
    };
    legend.append(button);
  }
}

function mark(ids, selectedId) {
  cy.elements().removeClass('faded active selected');
  const targets = ids.map(id=>cy.getElementById(id)).filter(item=>item.nonempty());
  if (!targets.length) return;
  cy.elements().addClass('faded');
  for (const item of targets) {
    if (item.isNode()) {
      item.closedNeighborhood().removeClass('faded');
      item.connectedEdges().addClass('active');
    } else {
      item.connectedNodes().removeClass('faded');
      item.addClass('active');
    }
    item.removeClass('faded');
    if (item.id()===selectedId || !selectedId) item.addClass('selected');
  }
}

function label(node) {
  const text = node.data('full_label') || node.data('label') || '未报告';
  const detail = cy && cy.zoom()>1.25;
  const limit = node.data('kind')==='Paper' ? (detail?32:14) : detail ? 34 : node.data('match') ? 23 : 16;
  return text.length > limit ? text.slice(0,limit)+'…' : text;
}

const nodeStyle = {
  shape:'ellipse',width:'data(weight)',height:'data(weight)','background-color':'data(color)',
  'border-width':1.8,'border-color':'#fff',label,'font-size':13,'font-weight':550,
  'text-wrap':'wrap','text-max-width':154,'text-valign':'bottom','text-margin-y':6,
  color:'#283449','text-outline-color':'#f4f6fc','text-outline-width':2,'min-zoomed-font-size':8,
};
const stylesheet = [
  {selector:'node',style:nodeStyle},
  {selector:'node[kind="Paper"]',style:{'font-size':11}},
  {selector:'node[?match]',style:{'font-weight':700,color:'#403a92','border-color':'#7971da','border-width':3}},
  {selector:'edge',style:{width:1.75,'line-color':'#a4ade0','target-arrow-color':'#9aa8da',
    'target-arrow-shape':'triangle','arrow-scale':.72,'curve-style':'bezier',
    label:'','font-size':12,color:'#485778','text-background-color':'#fcfdff','text-background-opacity':.95,
    'text-background-padding':3}},
  {selector:'edge[?indirect]',style:{'target-arrow-shape':'none','line-style':'dashed','line-dash-pattern':[5,4]}},
  {selector:'edge.active',style:{width:2.5,'line-color':'#766ec7','target-arrow-color':'#766ec7'}},
  {selector:'edge.selected, edge.labels',style:{label:'data(label)'}},
  {selector:'node.selected',style:{'border-width':4,'border-color':'#6157c5',
    'underlay-color':'#8c80e8','underlay-opacity':.22,'underlay-padding':7,'font-weight':700}},
  {selector:'.faded',style:{opacity:.24}},
  {selector:'.filtered',style:{display:'none'}},
];

function bindInteractions() {
  cy.on('tap', event=>{
    const target = event.target;
    const id = target===cy ? '' : target.id();
    const now = performance.now();
    if (latestTap && latestTap.id===id && now-latestTap.time<320) {
      clearTimeout(clickTimer);
      latestTap = null;
      if (!id) fit();
      else if (target.isNode()) emit({expand_id:id});
      return;
    }
    latestTap={id,time:now};
    if (!id) {
      mark([]);
      return;
    }
    mark([id],id);
    clearTimeout(clickTimer);
    clickTimer=setTimeout(()=>emit(target.isNode()?{node_id:id}:{relation_id:id}),320);
  });
  cy.on('mouseover','node,edge',event=>{
    const item=event.target;
    const point=item.isNode()?item.renderedPosition():item.renderedMidpoint();
    const bounds=canvas.getBoundingClientRect();
    const detail=item.isEdge() && item.data('indirect')
      ? item.data('paper_count')+' 篇论文 · '+item.data('group_count')+' 个实验组提及'
      : item.data('display_kind') || item.data('evidence_status');
    tooltip.textContent=[item.data('full_label')||item.data('label'),detail].filter(Boolean).join('\n');
    tooltip.hidden=false;
    tooltip.style.left=Math.max(8,Math.min(innerWidth-tooltip.offsetWidth-8,bounds.left+point.x+14))+'px';
    tooltip.style.top=Math.max(8,Math.min(innerHeight-tooltip.offsetHeight-8,bounds.top+point.y+14))+'px';
  });
  cy.on('mouseout pan zoom drag',()=>{tooltip.hidden=true;});
  cy.on('zoom',()=>{cy.nodes().updateStyle();});
}

function updateGraph(graph, selected) {
  const next = graph.version+graph.view+JSON.stringify([graph.nodes.map(n=>n.data.id),graph.edges.map(e=>e.data.id)]);
  const changedContext = (graph.context||graph.view)!==context;
  if (changedContext) {
    remember();
    context=graph.context||graph.view;
    hiddenKinds.clear();
    clearTimeout(clickTimer);
    latestTap=null;
  }
  if (!cy) {
    cy=cytoscape({container:canvas,elements:[],layout:{name:'preset'},style:stylesheet,
      minZoom:.15,maxZoom:4,wheelSensitivity:.24,hideEdgesOnViewport:false});
    bindInteractions();
  }
  if (next!==signature || changedContext) {
    const incoming=[...graph.nodes,...graph.edges];
    const known = new Set(incoming.map(item=>item.data.id));
    const saved = changedContext && savedViews.get(context);
    cy.batch(()=>{
      cy.elements().filter(item=>!known.has(item.id())).remove();
      const added=[];
      for(const item of incoming){
        const old=cy.getElementById(item.data.id);
        if(old.empty()){
          const created=cy.add(item);
          if(created.isNode()) added.push(created);
        } else old.data(item.data);
      }
      for(const node of added){
        const neighbors=node.neighborhood('node').filter(n=>!added.includes(n));
        if (neighbors.length) {
          const origin=neighbors.first().position();
          node.position({x:origin.x+32,y:origin.y+32});
        }
      }
      if (saved) cy.nodes().positions(n=>saved.positions.get(n.id())||n.position());
    });
    makeLegend(graph.nodes);
    showKinds();
    if (saved) {
      cy.viewport({zoom:saved.zoom,pan:saved.pan});
      working.hidden=true;
    } else if (changedContext || !signature) {
      layout(graph.highlight_ids||[]);
    }
    signature=next;
  }
  const matched=graph.highlight_ids||[];
  mark(selected?[...new Set([...matched,selected])]:matched,selected);
  document.body.dataset.graphView=graph.view;
  statusLine.textContent=graph.nodes.length+' 个节点 · '+graph.edges.length+' 条关系';
}

document.getElementById('zoom-in').onclick=()=>zoomBy(1.2);
document.getElementById('zoom-out').onclick=()=>zoomBy(1/1.2);
document.getElementById('fit').onclick=()=>fit();
document.getElementById('layout').onclick=()=>layout();
document.getElementById('labels').onclick=event=>{
  const button=event.currentTarget;
  const show=button.getAttribute('aria-pressed')!=='true';
  button.setAttribute('aria-pressed',String(show));
  if (cy) cy.edges().toggleClass('labels',show);
};
canvas.addEventListener('keydown',event=>{
  const commands={'+':()=>zoomBy(1.2),'-':()=>zoomBy(1/1.2),Escape:()=>fit()};
  if (commands[event.key]) {event.preventDefault();commands[event.key]();}
});
window.addEventListener('message',event=>{
  if (event.source!==window.parent || event.data?.type!=='streamlit:render') return;
  const args=event.data.args||{};
  if (args.graph && typeof cytoscape!=='undefined') updateGraph(args.graph,args.selected_id);
  send('streamlit:setFrameHeight',{height:document.getElementById('panel').offsetHeight+2});
});
let resizeTimer;
new ResizeObserver(()=>{
  clearTimeout(resizeTimer);
  resizeTimer=setTimeout(()=>{
    if(cy) cy.resize();
    send('streamlit:setFrameHeight',{height:document.getElementById('panel').offsetHeight+2});
  },100);
}).observe(document.getElementById('panel'));
send('streamlit:componentReady',{apiVersion:1});
send('streamlit:setFrameHeight',{height:document.getElementById('panel').offsetHeight+2});
