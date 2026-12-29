/* Eagle Eye sin conexion: primero la red; si no hay, la ultima copia guardada */
const C="eagle-eye-3",BASE=["./","manifest.json","icono-180.png","icono-192.png","icono-512.png"];
self.addEventListener("install",e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(BASE)).then(()=>self.skipWaiting()))});
self.addEventListener("activate",e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith("eagle-eye-")&&x!=C).map(x=>caches.delete(x)))).then(()=>self.clients.claim()))});
const guarda=async(k,r)=>{if(r.ok){const c=await caches.open(C);await c.put(k,r.clone())}return r};
self.addEventListener("fetch",e=>{const q=e.request,u=new URL(q.url);if(q.method!="GET"||u.pathname.endsWith("version.json"))return;
 if(q.mode=="navigate"){const red=fetch(q,{cache:"no-store"}).then(r=>guarda("./",r));e.waitUntil(red.catch(()=>{}));
  e.respondWith((async()=>{const v=await caches.match("./");if(!v)return red;try{const r=await Promise.race([red,new Promise((_,f)=>setTimeout(()=>f(0),5000))]);return r.ok?r:v}catch{return v}})());return}
 if(u.origin==location.origin||/^fonts\.(googleapis|gstatic)\.com$/.test(u.hostname))e.respondWith(caches.match(q).then(v=>v||fetch(q).then(r=>guarda(q,r))))});