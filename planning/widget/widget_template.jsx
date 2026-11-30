// Name:        xlerobot-mvp.jsx (built from widget_template.jsx)
// Type:        run
// Robot:       XLeRobot
// Purpose:     Mac desktop widget showing MVP hours left, when the MVP lands, and
//              today's scheduled tasks.
// Run:         install Übersicht, copy widget/xlerobot-mvp.jsx into its widgets folder
// Hardware:    none
// Output:      desktop widget; reads ~/Downloads/xlerobot-plan*.json
// Depends on:  Übersicht; plan file saved from the schedule page
// Status:      built, not installed yet (schedule page's save button not published)
// Last tested: 2026-11-09 (render test only)
//
// XLeRobot MVP desktop widget for Übersicht (https://tracesof.net/uebersicht/)
// Reads the newest xlerobot-plan.json from your Downloads folder, the file the
// schedule page saves when you click "Update desktop widget", and shows
// hours left, when the MVP lands, and what to work on today.
//
// Move it on screen: change TOP / RIGHT below.

const TOP = 40;      // px from the top of the screen
const RIGHT = 32;    // px from the right edge

export const refreshFrequency = 60 * 1000; // re-read the plan every minute

export const command = `f=$(ls -t "$HOME"/Downloads/xlerobot-plan*.json 2>/dev/null | head -n 1); if [ -n "$f" ]; then cat "$f"; fi`;

// ---------- same scheduler as the schedule page ----------
__SCHED__
// ----------------------------------------------------------

const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const WD = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const fmt = i => { const d = new Date(i * DAY); return MON[d.getUTCMonth()] + ' ' + d.getUTCDate(); };
const fmtLong = i => WD[new Date(i * DAY).getUTCDay()] + ', ' + fmt(i);
const hrs = h => { const r = Math.round((+h || 0) * 10) / 10; return r + ' h'; };
const todayIdx = () => { const n = new Date(); return Math.round(Date.UTC(n.getFullYear(), n.getMonth(), n.getDate()) / DAY); };
const plural = (n, w) => n + ' ' + w + (n === 1 ? '' : 's');

export const className = `
  top: ${TOP}px;
  right: ${RIGHT}px;
  width: 320px;
  font-family: -apple-system, "SF Pro Text", "Helvetica Neue", sans-serif;
  color: #eef3f4;
  background: rgba(16, 26, 29, 0.72);
  -webkit-backdrop-filter: blur(18px) saturate(1.4);
  backdrop-filter: blur(18px) saturate(1.4);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 16px;
  padding: 16px 18px 14px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);

  .eyebrow { font: 500 10.5px "SF Mono", Menlo, monospace; letter-spacing: .08em; text-transform: uppercase; color: #97aab0; }
  .big { display: flex; align-items: baseline; gap: 8px; margin-top: 4px; }
  .num { font-size: 40px; font-weight: 700; line-height: 1; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
  .unit { font-size: 15px; color: #97aab0; }
  .bar { height: 6px; background: rgba(255,255,255,0.10); border-radius: 3px; margin: 10px 0 4px; overflow: hidden; }
  .fill { height: 100%; background: #4cb8c4; border-radius: 3px; }
  .sub { font-size: 12px; color: #97aab0; font-variant-numeric: tabular-nums; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.10); }
  .k { font: 500 10px "SF Mono", Menlo, monospace; letter-spacing: .08em; text-transform: uppercase; color: #97aab0; }
  .v { font-size: 15px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .good { color: #6fd39b; }
  .bad { color: #f2867a; }
  .today { margin-top: 12px; padding-top: 12px; border-top: 1px solid rgba(255,255,255,0.10); }
  .thead { display: flex; justify-content: space-between; align-items: baseline; }
  ul { list-style: none; margin: 6px 0 0; padding: 0; display: flex; flex-direction: column; gap: 5px; }
  li { display: grid; grid-template-columns: 34px 1fr auto; gap: 6px; font-size: 13px; line-height: 1.3; }
  .id { font: 500 11px "SF Mono", Menlo, monospace; color: #97aab0; padding-top: 1px; }
  .h { font-size: 12px; color: #97aab0; font-variant-numeric: tabular-nums; }
  .foot { margin-top: 12px; font-size: 10.5px; color: #7d9198; }
  .msg { font-size: 13px; line-height: 1.45; color: #c7d3d6; margin-top: 6px; }
`;

export const render = ({ output, error }) => {
  let plan = null;
  try { plan = output && output.trim() ? JSON.parse(output) : null; } catch (e) { plan = null; }
  if (!plan || !plan.tasks) {
    return (
      <div>
        <div className="eyebrow">XLeRobot MVP</div>
        <div className="msg">
          {output && output.trim() ? "The plan file couldn't be read. " : 'No plan yet. '}
          Open the schedule page and click <b>Update desktop widget</b>. It saves xlerobot-plan.json to your Downloads folder.
        </div>
      </div>
    );
  }

  const today = todayIdx();
  const S = schedule(plan, { today });
  const counted = plan.tasks.filter(t => (t.priority || 1) <= 2 && t.status !== 'skipped');
  const doneH = counted.filter(t => t.status === 'done').reduce((s, t) => s + (+t.hours || 0), 0);
  const total = doneH + S.workLeft;
  const pct = total ? Math.round((doneH / total) * 100) : 100;
  const gap = S.availBefore - S.workLeft;
  const daysToDeadline = S.deadline - today;

  let landV = '—', landCls = '';
  if (S.unscheduled.length) { landV = 'Stuck'; landCls = 'bad'; }
  else if (S.finish == null) { landV = 'Done'; landCls = 'good'; }
  else { landV = fmt(S.finish); landCls = S.finish > S.deadline ? 'bad' : 'good'; }
  const late = S.finish != null ? S.finish - S.deadline : 0;

  const todays = plan.tasks
    .filter(t => isActive(t) && S.res[t.id] && S.res[t.id].days && S.res[t.id].days[today] > 0)
    .map(t => ({ t, hours: S.res[t.id].days[today] }));
  const todayH = todays.reduce((s, x) => s + x.hours, 0);
  const upcoming = todays.length ? [] : plan.tasks
    .filter(t => isActive(t) && S.res[t.id] && S.res[t.id].start != null && !S.res[t.id].milestone && S.res[t.id].start > today)
    .sort((a, b) => S.res[a.id].start - S.res[b.id].start).slice(0, 2);
  const stamp = plan.exportedAt || plan.savedAt;

  return (
    <div>
      <div className="eyebrow">{(plan.project && plan.project.name) || 'XLeRobot MVP'} · hours left</div>
      <div className="big"><span className="num">{Math.round(S.workLeft * 10) / 10}</span><span className="unit">hours of work</span></div>
      <div className="bar"><div className="fill" style={{ width: pct + '%' }}></div></div>
      <div className="sub">{hrs(doneH)} done · {pct}% of the MVP</div>

      <div className="grid">
        <div>
          <div className="k">MVP lands</div>
          <div className={'v ' + landCls}>{landV}</div>
          <div className="sub">{S.finish == null || S.unscheduled.length ? '' : late > 0 ? plural(late, 'day') + ' late' : late === 0 ? 'on the deadline' : plural(-late, 'day') + ' early'}</div>
        </div>
        <div>
          <div className="k">{gap >= 0 ? 'Spare' : 'Short by'}</div>
          <div className={'v ' + (gap >= 0 ? 'good' : 'bad')}>{hrs(Math.abs(gap))}</div>
          <div className="sub">{daysToDeadline >= 0 ? plural(daysToDeadline, 'day') + ' to ' + fmt(S.deadline) : 'deadline passed'}</div>
        </div>
      </div>

      <div className="today">
        <div className="thead">
          <span className="k">Today · {fmtLong(today)}</span>
          <span className="h">{todays.length ? hrs(todayH) : S.cap(today) === 0 ? 'Day off' : ''}</span>
        </div>
        {todays.length ? (
          <ul>{todays.map(({ t, hours }) => (
            <li key={t.id}><span className="id">{t.id}</span><span>{t.name}</span><span className="h">{hrs(hours)}</span></li>
          ))}</ul>
        ) : upcoming.length ? (
          <ul>{upcoming.map(t => (
            <li key={t.id}><span className="id">{t.id}</span><span>{t.name}</span><span className="h">{fmt(S.res[t.id].start)}</span></li>
          ))}</ul>
        ) : (
          <div className="msg">Nothing scheduled.</div>
        )}
      </div>

      <div className="foot">{stamp ? 'Plan from ' + new Date(stamp).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) + '. ' : ''}Mark tasks done on the schedule page, then click Update desktop widget.</div>
    </div>
  );
};
