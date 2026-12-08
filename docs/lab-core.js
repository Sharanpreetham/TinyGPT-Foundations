(function(root){
  function bpe(text, steps) {
    let tokens=Array.from(new TextEncoder().encode(text));
    const initial=tokens.length, vocab=Array.from({length:256},(_,i)=>[i]), history=[];
    for(let step=0;step<steps && tokens.length>1;step++) {
      const counts=new Map();
      for(let i=0;i<tokens.length-1;i++){const key=tokens[i]+','+tokens[i+1];counts.set(key,(counts.get(key)||0)+1);}
      const [key,count]=[...counts].sort((a,b)=>b[1]-a[1])[0];
      const pair=key.split(',').map(Number), id=vocab.length, next=[];
      vocab.push([...vocab[pair[0]],...vocab[pair[1]]]);
      for(let i=0;i<tokens.length;i++) {
        if(i+1<tokens.length && tokens[i]===pair[0] && tokens[i+1]===pair[1]){next.push(id);i++;}
        else next.push(tokens[i]);
      }
      history.push({pair,id,count,before:tokens.length,after:next.length}); tokens=next;
    }
    return {tokens,vocab,history,initial,decoded:new TextDecoder().decode(new Uint8Array(tokens.flatMap(t=>vocab[t])))};
  }
  function bigram(text, smoothing=1) {
    const chars='.abcdefghijklmnopqrstuvwxyz', counts=Array.from({length:27},()=>Array(27).fill(smoothing));
    const words=text.toLowerCase().match(/[a-z]+/g)||[];
    for(const word of words){const s='.'+word+'.';for(let i=0;i<s.length-1;i++) counts[chars.indexOf(s[i])][chars.indexOf(s[i+1])]++;}
    return {chars,words,counts,probabilities:counts.map(row=>{const sum=row.reduce((a,b)=>a+b,0);return row.map(v=>v/sum);})};
  }
  function gradient(x,w,b,target=1){const z=x*w+b,y=Math.tanh(z),loss=(y-target)**2,dy=2*(y-target),dz=dy*(1-y*y);return{x,w,b,z,y,loss,dy,dz,dx:dz*w,dw:dz*x,db:dz};}
  function makeNetwork(){
    const xs=[[2,3],[-1,2.5],[1,1],[1,-1]], ys=[1,-1,-1,1];
    let seed=42; const rand=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296*2-1;};
    const w=Array.from({length:4},()=>[rand(),rand()]),b=Array.from({length:4},rand),v=Array.from({length:4},rand);let c=rand();
    const forward=x=>{const h=w.map((r,i)=>Math.tanh(r[0]*x[0]+r[1]*x[1]+b[i]));return {h,y:Math.tanh(h.reduce((s,t,i)=>s+t*v[i],c))};};
    const predict=x=>forward(x).y;
    const loss=()=>xs.reduce((sum,x,i)=>sum+(predict(x)-ys[i])**2,0);
    function step(lr){
      const dw=w.map(()=>[0,0]),db=b.map(()=>0),dv=v.map(()=>0);let dc=0;
      xs.forEach((x,j)=>{const {h,y}=forward(x),d=2*(y-ys[j])*(1-y*y);dc+=d;h.forEach((z,i)=>{dv[i]+=d*z;const dh=d*v[i]*(1-z*z);db[i]+=dh;dw[i][0]+=dh*x[0];dw[i][1]+=dh*x[1];});});
      w.forEach((r,i)=>{r[0]-=lr*dw[i][0];r[1]-=lr*dw[i][1];b[i]-=lr*db[i];v[i]-=lr*dv[i];});c-=lr*dc;return loss();
    }
    return{predict,loss,step,xs,ys};
  }
  const api={bpe,bigram,gradient,makeNetwork};root.Lab=api;if(typeof module!=='undefined')module.exports=api;
})(globalThis);
