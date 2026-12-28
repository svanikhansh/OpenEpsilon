/* Hand-maintained: score history and mechanism results (measured in our runs; see private/research). */
window.OE_STAGES = [
  ['Square grid', 28.9377, 'every size on a grid'],
  ['First submission', 23.9025, 'soft search, strips, tightening'],
  ['Guillotine layouts', 23.8200, 'stage A, 30 sizes'],
  ['Size transfer', 23.8016, 'stage B, border growth and deletion'],
  ['Mechanism fan-out', 23.2515, 'seven new mechanisms, results stored'],
];
window.OE_MECH = [
  { name: 'Fault-line gadgets', credit: 'idea: Chris Deotte', status: 'win', sizes: 634, gain: 0.587, note: 'two offset grids joined by gadgets cut from our own packings; first pass and closure round 1' },
  { name: 'Rotated block in a grid', credit: 'idea: Göbel 1979; public scans', status: 'win', sizes: 16, gain: 0.156, note: '45° diamond blocks for sizes just above k²; first pass and closure round 1' },
  { name: 'Size transfer', credit: 'classical closure; cosmorin', status: 'win', sizes: 69, gain: 0.018, note: 'border growth and deletion between neighbouring sizes' },
  { name: 'Guillotine layouts', credit: 'Kearney and Shiu, 2002', status: 'win', sizes: 30, gain: 0.013, note: 'rectangles filled with grids or tilted strips' },
  { name: 'Family step down', credit: 'public lane notes; lucifer19', status: 'win', sizes: 124, gain: 0.061, note: 'cut a full row and column band out of a larger packing; first pass and closure round 1' },
  { name: 'Corner insert', credit: 'public forensics notes', status: 'win', sizes: 7, gain: 0.0041, note: 'a small packing in one corner, strips around it' },
  { name: 'Soft-to-rigid', credit: 'Nakajima, 2026', status: 'part', sizes: 3, gain: 0.0032, note: 'batched for GPU; tested on CPU so far' },
  { name: 'Basin hopping', credit: 'Evan Daniel', status: 'part', sizes: 3, gain: 0.0021, note: 'kick, quench, accept on side length' },
  { name: 'Fast hopper', credit: 'Ross Wade', status: 'part', sizes: 2, gain: 0.00023, note: 'local LP bound filters moves 4 to 50 times faster' },
  { name: 'Rotating LP compactor', credit: 'our own design', status: 'win', sizes: 0, gain: 0, note: 'the polisher every mechanism ends with' },
  { name: 'Exact upright refill', credit: 'Evan Daniel', status: 'dry', sizes: 0, gain: 0, note: 'always 1 to 16 squares short on our layouts' },
  { name: 'Hole growing', credit: 'Gensane and Ryckelynck, 2005', status: 'dry', sizes: 0, gain: 0, note: 'stops at the width of the hole' },
];
window.OE_RUNS = [
  { name: 'Closure loop, round 1', where: 'Local, 6 cores', work: 'fault lines, family steps, diamond blocks, corner inserts', status: 'done', note: '23.251 to 22.911' },
  { name: 'Mechanism fan-out', where: 'Local, 7 agents', work: 'seven mechanisms built and tested', status: 'done', note: '23.802 to 23.251' },
  { name: 'Tilted lattice', where: 'Cloud, Opus 5.5', work: 'one-angle lattice with an upright frame, n 400 to 1000', status: 'live', note: 'claim order may vary' },
  { name: 'Diagonal band with annealing', where: 'Cloud, Opus 5.5', work: 'thick tilted band that settles, n 300 to 900', status: 'live', note: '' },
  { name: 'Island genetic algorithm', where: 'Cloud, Opus 5.5', work: 'soft packings evolved on islands, n 20 to 200', status: 'live', note: '' },
  { name: 'Transplant', where: 'Cloud, Opus 5.5', work: 'move a region between our own packings', status: 'live', note: '' },
  { name: 'Quench', where: 'Cloud, Opus 5.5', work: 'shake and squeeze, n 50 to 400', status: 'live', note: '' },
  { name: 'Symmetric search', where: 'Cloud, Opus 5.5', work: 'half the squares free, mirror the rest, n 20 to 150', status: 'live', note: '' },
  { name: 'Hopper search', where: 'Cloud, Sonnet 5.5', work: 'fast hopper and basin hopping on the largest gaps', status: 'live', note: 'second run at 3 am' },
];
