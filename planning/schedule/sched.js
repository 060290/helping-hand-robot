// Name:        sched.js
// Type:        library
// Robot:       XLeRobot
// Purpose:     Scheduler shared by the MVP schedule page and the desktop widget: places
//              each task on days using weekly hours, days off, priorities and dependencies.
// Run:         not run directly; planning/build.py embeds it in the page and the widget
// Hardware:    none
// Output:      schedule(plan) returns start/end days per task, finish date, hours left
// Depends on:  nothing
// Status:      works
// Last tested: 2026-11-09

const DAY = 86400000;
function dIdx(s) { const [y, m, d] = String(s).split('-').map(Number); return Math.round(Date.UTC(y, m - 1, d) / DAY); }
function dStr(i) { return new Date(i * DAY).toISOString().slice(0, 10); }
function isActive(t) { return t.status !== 'done' && t.status !== 'skipped'; }

function schedule(plan, opts) {
  // Re-plan from today once the start date has passed
  const today = opts && opts.today != null ? opts.today : -Infinity;
  const start = Math.max(dIdx(plan.project.start), today), deadline = dIdx(plan.project.deadline);
  const off = new Set((plan.daysOff || []).filter(Boolean).map(dIdx));
  const periods = (plan.availability || []).filter(p => p.from && p.to)
    .map(p => ({ a: dIdx(p.from), b: dIdx(p.to), rate: Math.max(0, +p.hoursPerWeek || 0) / 7 }))
    .sort((x, y) => x.a - y.a);
  const last = periods[periods.length - 1];
  const cap = d => {
    if (d < start || off.has(d)) return 0;
    for (const p of periods) if (d >= p.a && d <= p.b) return p.rate;
    return last && d > last.b ? last.rate : 0;
  };

  const byId = new Map(plan.tasks.map(t => [t.id, t]));
  const gOrder = new Map(plan.groups.map((g, i) => [g.id, i]));
  const key = new Map(plan.tasks.map((t, i) => [t.id, [t.priority || 1, gOrder.has(t.group) ? gOrder.get(t.group) : 99, i]]));
  const cmp = (a, b) => { const x = key.get(a.id), y = key.get(b.id); for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] - y[i]; return 0; };
  const activeDeps = t => (t.deps || []).filter(id => byId.has(id) && isActive(byId.get(id)));

  // Dependency loops among active tasks
  const inLoop = new Set(), color = {};
  const visit = (id, stack) => {
    color[id] = 1; stack.push(id);
    for (const dep of activeDeps(byId.get(id))) {
      if (color[dep] === 1) { stack.slice(stack.indexOf(dep)).forEach(x => inLoop.add(x)); }
      else if (!color[dep]) visit(dep, stack);
    }
    stack.pop(); color[id] = 2;
  };
  plan.tasks.filter(isActive).forEach(t => { if (!color[t.id]) visit(t.id, []); });

  const pending = plan.tasks.filter(t => isActive(t) && !inLoop.has(t.id)).sort(cmp);
  const res = {}, rem = {};
  pending.forEach(t => { rem[t.id] = Math.max(0, +t.hours || 0); });
  const readyDay = t => {
    let r = start;
    for (const id of activeDeps(t)) { const x = res[id]; if (!x || x.avail == null) return null; r = Math.max(r, x.avail); }
    return r;
  };
  let left = pending.length;
  const LIMIT = start + 730;
  for (let d = start; left > 0 && d <= LIMIT; d++) {
    let c = cap(d);
    for (let pass = 0; pass < 2; pass++) {
      // Finish what's already started before picking up something new
      // (within the same priority, so a stretch task never holds up a must-do)
      const isStarted = t => (res[t.id] && res[t.id].end == null) ? 0 : 1;
      const order = pending.slice().sort((a, b) =>
        ((a.priority || 1) - (b.priority || 1)) || (isStarted(a) - isStarted(b)) || cmp(a, b));
      for (const t of order) {
        const r = res[t.id];
        if (r && r.end != null) continue;
        const rd = readyDay(t);
        if (rd == null || rd > d) continue;
        const wait = Math.max(0, Math.round(+t.waitDays || 0));
        if (rem[t.id] <= 1e-9) { res[t.id] = { start: d, end: d, avail: d + wait, milestone: true }; left--; continue; }
        if (c <= 1e-9) continue;
        const use = Math.min(c, rem[t.id]);
        c -= use; rem[t.id] -= use;
        if (!res[t.id]) res[t.id] = { start: d, days: {} };
        res[t.id].days[d] = (res[t.id].days[d] || 0) + use;
        if (rem[t.id] <= 1e-6) { res[t.id].end = d; res[t.id].avail = d + 1 + wait; left--; }
      }
    }
  }
  // finish = last day of work or waiting
  for (const id in res) { const r = res[id]; if (r.end != null) r.finish = r.milestone ? r.avail : Math.max(r.end, r.avail - 1); }

  let availBefore = 0;
  for (let d = start; d <= deadline; d++) availBefore += cap(d);
  const core = plan.tasks.filter(t => isActive(t) && (t.priority || 1) <= 2);
  const workLeft = core.reduce((s, t) => s + (+t.hours || 0), 0);
  const stretchLeft = plan.tasks.filter(t => isActive(t) && (t.priority || 1) > 2).reduce((s, t) => s + (+t.hours || 0), 0);
  let finish = null, unscheduled = [];
  for (const t of core) {
    const r = res[t.id];
    if (!r || r.finish == null) unscheduled.push(t.id); else finish = finish == null ? r.finish : Math.max(finish, r.finish);
  }
  return { start, deadline, cap, res, inLoop, availBefore, workLeft, stretchLeft, finish, unscheduled, periods, off };
}

if (typeof module !== 'undefined') module.exports = { schedule, dIdx, dStr };
