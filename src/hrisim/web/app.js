"use strict"
// The page. It talks only to the server that sent it, see docs/interfaces/http-api.md.
// The address holds what is shown: #new, #<run> or #<run>/<environment>.

const $ = id => document.getElementById(id)
const RESULTS = ["success", "failure", "violation", "timeout", "invalid"]
const STATES = { queued: "Queued", starting: "Starting", running: "Running", stopped: "Stopped", finished: "Finished", failed: "Failed" }
const OVER = ["stopped", "finished", "failed"]
// How a tile looks: a color, and a shape, so that color is never the only difference.
const LOOKS = {
  now: [["Running", "blue", "full"], ["Violated in this episode", "red", "dot"], ["All episodes done", "gray", "small"], ["Waiting for a fair start", "gray", "ring"]],
  last: [["Success", "blue", "full"], ["Failure", "yellow", "ring"], ["Violated a zone", "red", "dot"], ["Timeout", "gray", "small"], ["Invalid", "gray", "ring"], ["None yet", "gray", "point"]],
}

let runs = []           // the list, as the server sends it
let run = null          // the shown run
let env = 0             // the open environment
let live = null         // the connection to the shown run while it goes on
let grid = null         // the newest grid message
let zones = null        // the newest zones message
let curve = []          // the last clearances of the open environment
let recording = null    // the length and the episodes of the recording that is open
let played = null       // the newest message about where it is
let tries = 0           // how often to look again for a recording that is being opened
const tiles = {}        // what each of the two grids shows: its environments, the size of a tile and how many are in a row

function make(tag, text, attributes = {}) {
  const element = document.createElement(tag)
  if (text !== undefined) element.textContent = text
  for (const [name, value] of Object.entries(attributes)) value === false || element.setAttribute(name, value === true ? "" : value)
  return element
}

async function api(path, options) {
  const answer = await fetch("api/" + path, options)
  const body = await answer.json()
  if (!answer.ok) throw Object.assign(new Error(body.error), body)
  return body
}

const percent = value => value === null || value === undefined ? "–" : (value * 100).toFixed(1) + "%"
const count = value => value === null || value === undefined ? "–" : value.toLocaleString("en")
const unit = (value, factor, digits, name) => value === null || value === undefined ? "–" : (value * factor).toFixed(digits) + " " + name
const range = rate => rate && rate.value !== null ? `95% interval ${percent(rate.low)} to ${percent(rate.high)}` : ""
const time = seconds => seconds ? new Date(seconds * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : ""

// Keeps the elements and changes only their text, so that nothing flickers and the focus stays.
function showNumbers(list, items) {
  items.forEach(([name, value, note = "", bad = false], i) => {
    const item = list.children[i] ?? list.appendChild(make("div"))
    if (!item.children.length) item.append(make("dt"), make("dd"), make("small"))
    const texts = [name, value, note]
    texts.forEach((text, k) => { if (item.children[k].textContent !== text) item.children[k].textContent = text })
    item.children[1].classList.toggle("bad", bad)
  })
  while (list.children.length > items.length) list.lastChild.remove()
}

// ---------- The list of runs ----------

const rows = new Map()

function showRuns() {
  for (const item of runs) {
    let row = rows.get(item.id)
    if (!row) {
      const link = make("a", undefined, { href: "#" + item.id })
      row = { item: make("li"), link, name: make("b"), state: make("span"), bar: make("progress", undefined, { max: 1 }) }
      link.append(row.name, row.state, row.bar)
      row.item.append(link)
      rows.set(item.id, row)
    }
    const success = item.success_rate === null ? "" : `, ${percent(item.success_rate)} success`
    row.name.textContent = item.name
    row.state.textContent = STATES[item.state] + success + (item.started ? `, ${time(item.started)}` : "")
    row.bar.value = item.episodes_total ? item.episodes_done / item.episodes_total : 0
    row.bar.hidden = OVER.includes(item.state)
    row.bar.setAttribute("aria-label", `Progress of ${item.name}`)
    if (run && run.id === item.id) row.link.setAttribute("aria-current", "page")
    else row.link.removeAttribute("aria-current")
  }
  const order = runs.map(item => rows.get(item.id).item)
  if (order.length !== $("runs").children.length || order.some((item, i) => item !== $("runs").children[i])) $("runs").replaceChildren(...order)
  $("no-runs").hidden = runs.length > 0
}

async function refresh() {
  try {
    runs = await api("runs")
    $("trouble").textContent = ""
  } catch (error) {
    $("trouble").textContent = error.error ?? "The server does not answer. Runs go on without it."
    return
  }
  showRuns()
  const known = run && runs.find(item => item.id === run.id)
  if (run && !known) location.hash = ""                    // it was taken out of the queue
  else if (run && known.state !== run.state) showRun(run.id)
  else if (run && run.state === "running" && !live) listen()
}

// ---------- One run ----------

function showPage() {
  const [id, open] = decodeURIComponent(location.hash.slice(1)).split("/")
  if (run && run.id === id) {
    if (open === undefined) return
    if (OVER.includes(run.state)) return openRecording(Number(open) || 0)
    env = Number(open) || 0
    return openEnvironment()
  }
  leave()
  $("new").hidden = id !== "new"
  $("run").hidden = true
  $("empty").hidden = Boolean(id)
  if (id && id !== "new") {
    env = Number(open) || 0
    showRun(id)
  }
  showRuns()
}

function leave() {
  const old = live
  run = live = grid = zones = recording = played = null
  curve = []
  old?.close()
  $("view").hidden = $("player").hidden = true
  $("view").removeAttribute("src")
  $("player-note").textContent = ""
}

async function showRun(id) {
  const again = run && run.id === id
  let found
  try { found = await api("runs/" + id) } catch (error) {
    $("empty").hidden = false
    $("trouble").textContent = error.message
    return
  }
  if (decodeURIComponent(location.hash.slice(1)).split("/")[0] !== id) return   // another one was picked meanwhile
  const before = run
  if (again) leave()
  run = found
  run.recorded = new Set(run.recorded_envs)
  const over = OVER.includes(run.state), running = run.state === "running"
  $("run").hidden = false
  $("empty").hidden = true
  $("run-name").textContent = run.name
  $("run-state").textContent = STATES[run.state] + (run.edited ? ", zones were changed" : "")
  $("stop").hidden = over
  $("stop").disabled = false
  $("stop").textContent = run.state === "queued" ? "Cancel" : "Stop"
  $("resume").hidden = !run.can_resume
  $("resume").disabled = false
  $("run-note").textContent = run.error ?? {
    queued: "Waits until the run before it is over.", starting: "The simulation is being prepared. The first time on a computer this takes a minute or two.",
  }[run.state] ?? ""
  $("run-note").classList.toggle("bad", run.state === "failed")
  $("numbers").replaceChildren()
  if (run.summary) showSummary(run.summary)
  $("files").replaceChildren(...(over ? ["Files: ", ...fileLinks()] : []))
  document.querySelector(".halves").hidden = !(running || (over && run.summary))
  $("live").hidden = !running
  $("pick").hidden = !running && !run.recorded.size
  $("play").hidden = running || !run.recorded.size
  $("one-title").textContent = running ? "Open environment" : "Recording"
  $("env").max = (run.num_envs ?? 1) - 1
  if (!before || before.id !== id || before.state !== run.state) $("shown").value = running ? "now" : "last"
  $("zones").replaceChildren()
  $("answer").textContent = ""
  if (running) {
    $("view").src = `api/runs/${id}/viewer/`
    $("view").hidden = false
    listen()
  } else if (over && run.summary) {
    const open = location.hash.split("/")[1]
    if (run.recorded.size) showChosen(run.recorded_envs[0])
    openRecording(open === undefined ? env : Number(open) || 0)
    try {
      const last = await api(`runs/${id}/grid`)
      if (run && run.id === id) { grid = last; drawGrid() }
    } catch (error) { $("run-note").textContent = error.message }
  }
  showRuns()
}

function* fileLinks() {
  const names = ["episodes.csv", "summary.json", "config.yaml", "config.resolved.yaml", ...(run.edited ? ["changes.jsonl"] : [])]
  for (const name of run.summary ? names : ["config.yaml", "log.txt"]) {
    yield make("a", name, { href: `api/runs/${run.id}/files/${name}`, target: "_blank" })
    yield "  "
  }
}

function showSummary(summary) {
  const m = summary.metrics, items = [["Success", percent(m.success_rate.value), range(m.success_rate)]]
  if (Object.keys(summary.zones).length) items.push(["Violations", percent(m.violation_rate.value), range(m.violation_rate)])
  if (m.collision_rate && m.collision_rate.value !== null) items.push(["Collisions", percent(m.collision_rate.value), range(m.collision_rate)])
  if (m.time_to_goal_s.value !== null) items.push(["Time to goal", m.time_to_goal_s.value.toFixed(2) + " s"])
  items.push(["Episodes", count(summary.episodes.total), summary.episodes.planned > summary.episodes.total ? `of ${count(summary.episodes.planned)} planned` : ""])
  items.push(["Speed", summary.speed.times_real_time.toFixed(1) + "×", "times real time"])
  showNumbers($("numbers"), items)
}

function listen() {
  const id = run.id, socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/runs/${id}/live`)
  live = socket
  socket.onopen = () => run.state === "running" ? openEnvironment() : send({ open: env })
  socket.onclose = () => {
    if (live !== socket) return
    live = null
    if (run.state === "running") refresh()   // it is over, or the server went away
    else if (recording) closeRecording()
    else if (--tries > 0) setTimeout(() => { if (run?.id === id && !live && !$("view").hidden) listen() }, 500)   // it is still being opened
  }
  socket.onmessage = event => {
    if (live !== socket) return
    const message = JSON.parse(event.data)
    ;({ progress: showProgress, grid: m => { grid = m; drawGrid() }, env: showEnvironment, zones: showZones, answer: showAnswer, recording: showRecording, player: showPlayer })[message.type]?.(message)
  }
}

const send = request => live?.readyState === WebSocket.OPEN && live.send(JSON.stringify(request))

function showProgress(m) {
  const zoned = m.violation_rate.value !== null
  showNumbers($("numbers"), [
    ["Success", percent(m.success_rate.value), range(m.success_rate)], ["Violations", zoned ? percent(m.violation_rate.value) : "–", range(m.violation_rate)],
    ...(m.collision_rate.value !== null ? [["Collisions", percent(m.collision_rate.value), range(m.collision_rate)]] : []),
    ["Episodes", count(m.episodes_done), `of ${count(m.episodes_total)}`], ["Speed", m.times_real_time.toFixed(1) + "×", "times real time"],
    ["Simulated", m.simulated_s.toFixed(0) + " s", ""],
  ])
  if (m.changes) $("run-state").textContent = "Running, zones were changed"
}

// ---------- All environments ----------

// A violation counts more than how the episode ended, because by default it does not end it.
const code = i => $("shown").value === "now" ? grid.now[i] : grid.last[i] < 0 ? RESULTS.length : grid.violated[i] ? 2 : grid.last[i]

function drawTile(context, x, y, size, [, color, shape], colors) {
  const inner = size - 1 - (size > 7), middle = [x + inner / 2, y + inner / 2]
  context.fillStyle = context.strokeStyle = colors[color]
  if (shape === "full" || shape === "dot") context.fillRect(x, y, inner, inner)
  if (shape === "small") context.fillRect(x + inner * .22, y + inner * .22, inner * .56, inner * .56)
  if (shape === "point") context.fillRect(x + inner * .4, y + inner * .4, inner * .2, inner * .2)
  if (shape === "ring") { context.lineWidth = Math.max(1, inner / 6); context.strokeRect(x + context.lineWidth / 2, y + context.lineWidth / 2, inner - context.lineWidth, inner - context.lineWidth) }
  if (shape === "dot") { context.fillStyle = colors.card; context.beginPath(); context.arc(...middle, inner / 5, 0, 7); context.fill() }
}

function palette() {
  const style = getComputedStyle(document.documentElement)
  return Object.fromEntries(["blue", "red", "yellow", "gray", "card", "ink"].map(name => [name, style.getPropertyValue("--" + name).trim()]))
}

function surface(canvas, width, height) {
  const sharp = window.devicePixelRatio || 1
  if (canvas.width !== Math.round(width * sharp) || canvas.height !== Math.round(height * sharp)) {
    canvas.width = Math.round(width * sharp); canvas.height = Math.round(height * sharp)
    canvas.style.width = width + "px"; canvas.style.height = height + "px"
  }
  const context = canvas.getContext("2d")
  context.setTransform(sharp, 0, 0, sharp, 0, 0)
  context.clearRect(0, 0, width, height)
  return context
}

// One grid during a run. Afterwards two: the recorded environments, where a click plays one, and the others, which only show their results.
function drawGrid() {
  if (!grid || $("all").clientWidth === 0) return
  const split = run.state !== "running" && run.recorded.size > 0
  const looks = LOOKS[$("shown").value], colors = palette(), counts = looks.map(() => 0), all = [...grid.now.keys()]
  const rest = split ? all.filter(i => !run.recorded.has(i)) : []
  $("all-title").textContent = split ? "Recorded environments, click one to watch it" : "All environments"
  $("grid").classList.toggle("choice", split || run.state === "running")
  $("others").hidden = !rest.length
  drawTiles($("grid"), split ? run.recorded_envs : all, looks, colors, counts)
  if (rest.length) drawTiles($("rest"), rest, looks, colors, counts)
  const texts = looks.map(([name], i) => `${name}: ${count(counts[i])}`)
  if ($("legend").children.length !== looks.length || $("legend").dataset.kind !== $("shown").value) {
    $("legend").dataset.kind = $("shown").value
    $("legend").replaceChildren(...looks.map(look => {
      const item = make("li"), sample = make("canvas")
      drawTile(surface(sample, 16, 16), 1, 1, 16, look, colors)
      item.append(sample, make("span"))
      return item
    }))
  }
  texts.forEach((text, i) => $("legend").children[i].lastChild.textContent = text)
}

// Adds what it draws to counts.
function drawTiles(canvas, envs, looks, colors, counts) {
  const n = envs.length, width = canvas.parentElement.clientWidth, own = looks.map(() => 0)
  const size = Math.max(4, Math.min(24, Math.floor(Math.sqrt(width * Math.min(width, 520) / n)))), columns = Math.floor(width / size)
  tiles[canvas.id] = { envs, size, columns }
  const context = surface(canvas, width, Math.ceil(n / columns) * size)
  envs.forEach((i, place) => {
    own[code(i)]++
    drawTile(context, (place % columns) * size, Math.floor(place / columns) * size, size, looks[code(i)], colors)
  })
  const open = canvas.classList.contains("choice") ? envs.indexOf(env) : -1
  if (open >= 0) {
    context.strokeStyle = colors.ink
    context.lineWidth = 2
    context.strokeRect((open % columns) * size, Math.floor(open / columns) * size, size - 1, size - 1)
  }
  own.forEach((found, i) => counts[i] += found)
  canvas.setAttribute("aria-label", `${n} environments. ${looks.map(([name], i) => `${name}: ${count(own[i])}`).join(", ")}`)
}

function tileAt(event) {
  const shown = grid && tiles[event.target.id]
  if (!shown) return null
  const x = Math.floor(event.offsetX / shown.size)
  return x < shown.columns ? shown.envs[x + shown.columns * Math.floor(event.offsetY / shown.size)] ?? null : null
}

$("grid").onclick = event => {
  const i = tileAt(event)
  if (i !== null && $("grid").classList.contains("choice")) choose(i)
}
for (const canvas of [$("grid"), $("rest")]) {
  const tip = canvas.nextElementSibling
  canvas.onmousemove = event => {
    const i = tileAt(event)
    tip.hidden = i === null
    if (i === null) return
    const last = grid.last[i] < 0 ? "" : `, last result ${RESULTS[grid.last[i]]}${grid.violated[i] ? ", violated a zone" : ""}`
    tip.textContent = `Environment ${i}: ${grid.episodes[i]} done${last}`
    tip.style.top = event.offsetY + 16 + "px"
    tip.style.left = Math.max(0, Math.min(event.offsetX, canvas.clientWidth - tip.clientWidth)) + "px"
  }
  canvas.onmouseleave = () => { tip.hidden = true }
}
$("shown").onchange = drawGrid
addEventListener("resize", drawGrid)
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { delete $("legend").dataset.kind; drawGrid() })

// ---------- The open environment ----------

function choose(i) {
  if (OVER.includes(run.state)) openRecording(i, true)     // also if the address has this one already
  location.hash = `${run.id}/${i}`
}

function openEnvironment() {
  if (!run || run.state !== "running") return
  env = Math.max(0, Math.min(env, (run.num_envs ?? 1) - 1))
  curve = []
  $("env").value = env
  send({ open: env })
  drawGrid()
}

$("pick").onsubmit = event => { event.preventDefault(); choose(Number($("env").value)) }
$("play").onclick = () => openRecording(env, true)

function showEnvironment(m) {
  if (m.env !== env) return
  showNumbers($("values"), [
    ["Clearance", unit(m.clearance_m, 1000, 0, "mm"), m.violated ? "violated in this episode" : "", m.clearance_m !== null && m.clearance_m < 0],
    ["Distance to human", unit(m.separation_m, 1, 2, "m")], ["Robot speed", unit(m.speed_mps, 1, 2, "m/s")],
    ["Distance to goal", unit(m.goal_distance_m, 1000, 0, "mm")], ["Episode", String(m.episode + 1), `${m.time_s.toFixed(1)} s`],
  ])
  curve.push(m.clearance_m)
  if (curve.length > 200) curve.shift()
  const known = curve.filter(value => value !== null), low = Math.min(0, ...known), high = Math.max(.02, ...known)
  const y = value => 86 - 82 * (value - low) / (high - low)
  let path = "", gap = true
  curve.forEach((value, i) => { if (value !== null) path += `${gap ? "M" : "L"}${(i * 2).toFixed(0)} ${y(value).toFixed(1)}`; gap = value === null })
  if (!$("curve").children.length) for (const tag of ["line", "path"]) $("curve").append(document.createElementNS("http://www.w3.org/2000/svg", tag))
  const [zero, line] = $("curve").children
  for (const [name, value] of Object.entries({ x1: 0, x2: 400, y1: y(0), y2: y(0) })) zero.setAttribute(name, value)
  line.setAttribute("d", path)
  $("curve-top").textContent = known.length ? (high * 1000).toFixed(0) : ""
  $("curve-low").textContent = known.length ? (low * 1000).toFixed(0) : ""
}

// ---------- The recording of a run that is over ----------
// All browsers share one replay. So everything here only asks, and what comes back is shown.

let at = 0              // the frame that is shown
let asked = null        // the frame asked for last, and until when older messages are not believed
let dragging = null     // while the bar is held: whether to play on afterwards

// Selects the recording of this environment, and shows it if the replay is open. start: open it otherwise, which ends the one of another run.
function openRecording(i, start = false) {
  if (!run.recorded.has(i)) {
    const [first, last] = [run.recorded_envs[0], run.recorded_envs.at(-1)]
    $("player-note").textContent = !run.recorded.size ? "This run has no recording. Either its config says “record_envs: 0”, or it ended too early."
      : `Environment ${i} was not recorded, only ${first === last ? first : `${first} to ${last}`}. “record_envs” under “output” in the config says how many are.`
    $("env").value = env
    return
  }
  $("player-note").textContent = ""
  showChosen(i)
  if (live) send({ open: i })                              // while it is still being opened, this is sent once it is
  else if (start) {
    $("view").src = `api/runs/${run.id}/viewer/`
    $("view").hidden = false
    tries = 120
    listen()
  }
}

function showChosen(i) {
  env = i
  $("env").value = i
  $("one-title").textContent = `Recording of environment ${i}`
  drawGrid()
}

function showRecording(m) {
  recording = m
  asked = dragging = null
  showChosen(m.env)                                        // somebody else may have picked another one
  $("play").hidden = true                                  // from here on there are better controls
  $("view").hidden = $("player").hidden = !m.frames
  $("player-note").textContent = m.frames ? "" : "The recording of this environment is empty, because the run was stopped too early."
  $("episode").replaceChildren(...m.episodes.map((e, i) => make("option", `${e.episode + 1} of ${m.episodes.length}: ${e.result ?? "not finished"}`, { value: i })))
  $("speed").replaceChildren(...m.speeds.map(speed => make("option", ({ .25: "¼", .5: "½" }[speed] ?? speed) + "×", { value: speed })))
}

function closeRecording() {
  recording = played = null
  $("view").hidden = $("player").hidden = true
  $("view").removeAttribute("src")                         // otherwise it would try to connect for ever
  $("play").hidden = false
  $("player-note").textContent = "This recording was closed, because another one was opened or the server stopped."
}

function showPlayer(m) {
  if (m.env !== recording?.env) return                     // sent before another one was opened
  played = m
  const length = recording.episodes[episodeOf(m.frame)].duration_s
  $("moment").textContent = `${m.time_s.toFixed(1)} s of ${length.toFixed(1)} s`
  $("bar").setAttribute("aria-valuetext", $("moment").textContent)
  if (dragging !== null) return
  $("toggle").textContent = m.playing ? "Pause" : "Play"
  if (Number($("speed").value) !== m.speed) $("speed").value = m.speed
  if (asked && m.sought !== asked.frame && performance.now() < asked.until) return   // sent before it knew, so the bar would jump back
  asked = null
  place(m.frame)
}

const episodeOf = frame => recording.episodes.findLastIndex(e => e.first <= frame)

function place(frame) {
  const i = episodeOf(frame), { first, frames } = recording.episodes[i]
  at = frame
  $("bar").max = frames - 1
  $("bar").value = frame - first
  if (Number($("episode").value) !== i) $("episode").value = i
}

function seek(frame) {
  asked = { frame: Math.max(0, Math.min(frame, recording.frames - 1)), until: performance.now() + 1000 }
  send({ seek: asked.frame })
  place(asked.frame)
}

function step(frames) {
  if (played.playing) send({ play: false })
  seek(at + frames)
}

const toEpisode = i => seek(recording.episodes[(i + recording.episodes.length) % recording.episodes.length].first)   // after the last one comes the first

$("toggle").onclick = () => send({ play: !played.playing })
$("back").onclick = () => step(-1)
$("forward").onclick = () => step(1)
$("before").onclick = () => toEpisode(episodeOf(at) - 1)
$("after").onclick = () => toEpisode(episodeOf(at) + 1)
$("episode").onchange = () => toEpisode(Number($("episode").value))
$("speed").onchange = () => send({ speed: Number($("speed").value) })
$("bar").oninput = () => seek(recording.episodes[episodeOf(at)].first + Number($("bar").value))
$("bar").onpointerdown = () => {                           // it must not run away from the hand
  dragging = played.playing
  if (dragging) send({ play: false })
}
for (const over of ["pointerup", "pointercancel", "blur"]) addEventListener(over, () => {
  if (dragging) send({ play: true })
  dragging = null
})

function playerKeys(event) {
  const inView = event.view !== window, on = event.target
  if (!recording?.frames || event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return
  if (on.closest("input, select, textarea") && !(on === $("bar") && event.key === " ")) return
  if (event.key === " " && !on.closest("button, a, summary")) $("toggle").click()
  else if (event.key === "ArrowLeft" && !inView) step(-1)  // in the 3D view they move the camera
  else if (event.key === "ArrowRight" && !inView) step(1)
  else return
  event.preventDefault()
}
addEventListener("keydown", playerKeys)
$("view").onload = () => $("view").contentWindow.addEventListener("keydown", playerKeys)   // its own document, so keys pressed there don't arrive here

// ---------- Zones ----------

const SIZES = { sphere: ["Radius"], capsule: ["Radius", "Length"], box: ["Size x", "Size y", "Size z"] }
const where = () => document.querySelector("input[name=where]:checked").value === "one" ? { envs: [env] } : {}
const change = request => {
  $("answer").classList.remove("bad")
  $("answer").textContent = send({ change: { ...request, ...where() } }) === false ? "The run is not connected." : "Sent."
}

function field(form, name, text, value, limits = {}) {
  const label = make("label", text), input = make("input", undefined, { type: "number", step: "any", name, required: true, ...limits })
  input.value = input.defaultValue = value
  label.append(input)
  form.append(label)
}

function showAnswer(m) {
  $("answer").textContent = m.ok ? `Done: ${m.message}.` : `Not possible: ${m.message}.`
  $("answer").classList.toggle("bad", !m.ok)
}

function showZones(m) {
  if (m.env !== env) return
  const open = new Set([...$("zones").children].filter(d => d.open).map(d => d.dataset.name)), focus = document.activeElement?.dataset?.focus
  zones = m
  $("zones").replaceChildren(...m.items.map(zone => {
    const box = make("details", undefined, { "data-name": zone.name, open: open.has(zone.name) }), form = make("form")
    box.append(make("summary", `${zone.name}: ${zone.shape.replace("_", " ")}, ${zone.rule === "keep_in" ? "stay inside" : "stay out"}${zone.on ? "" : ", off"}`), form)
    if (zone.movable && zone.shape in SIZES) {
      zone.position.forEach((value, i) => field(form, `position${i}`, "Position " + "xyz"[i], value))
      zone.size.forEach((value, i) => field(form, `size${i}`, SIZES[zone.shape][i], value, { min: 0 }))
    }
    field(form, "margin", "Margin", zone.margin, { min: 0 })
    const label = make("label", undefined, { class: "check" }), on = make("input", undefined, { type: "checkbox", name: "on" })
    on.checked = zone.on
    label.append(on, "On")
    form.append(label, make("button", "Apply", { "data-focus": "apply " + zone.name }))
    form.onsubmit = event => {
      event.preventDefault()
      // Only what was changed, because the rest may differ between environments.
      const request = { action: "set", zone: zone.name }, changed = [...form.elements].filter(i => i.type === "number" && i.value !== i.defaultValue).map(i => i.name)
      for (const name of ["position", "size"]) if (changed.some(c => c.startsWith(name))) request[name] = zone[name].map((_, i) => Number(form.elements[name + i].value))
      if (changed.includes("margin")) request.margin = Number(form.elements.margin.value)
      if (on.checked !== zone.on) request.on = on.checked
      if (Object.keys(request).length === 2) { $("answer").classList.remove("bad"); $("answer").textContent = "Nothing was changed." } else change(request)
    }
    return box
  }))
  if (focus) document.querySelector(`[data-focus="${CSS.escape(focus)}"]`)?.focus()
  $("add").querySelector("summary").textContent = `Add a zone (${m.free_slots} free)`
}

function addForm(shape = "box") {
  const form = $("add").querySelector("form"), name = form.elements.name?.value ?? "", label = text => make("label", text)
  const named = label("Name"), kind = label("Shape"), select = make("select", undefined, { name: "shape" })
  named.append(make("input", undefined, { name: "name", required: true, pattern: "[\\w\\-]+", size: 12, title: "Letters, digits, - and _" }))
  for (const option of Object.keys(SIZES)) select.append(make("option", option, { selected: option === shape }))
  kind.append(select)
  form.replaceChildren(named, kind)
  form.elements.name.value = name
  SIZES[shape].forEach((text, i) => field(form, `size${i}`, text, .2, { min: 0 }))
  ;[.5, 0, .3].forEach((value, i) => field(form, `position${i}`, "Position " + "xyz"[i], value))
  field(form, "margin", "Margin", 0, { min: 0 })
  form.append(make("button", "Add"))
  select.onchange = () => { addForm(select.value); form.elements.shape.focus() }
  form.onsubmit = event => {
    event.preventDefault()
    const number = field => Number(form.elements[field].value), size = SIZES[shape].map((_, i) => number(`size${i}`))
    const sizes = { sphere: { radius: size[0] }, capsule: { radius: size[0], length: size[1] }, box: { size } }[shape]
    change({ action: "add", zone: { name: form.elements.name.value, shape: { type: shape, ...sizes }, position: [0, 1, 2].map(i => number(`position${i}`)), margin: number("margin") } })
  }
}

// ---------- Starting and stopping ----------

$("stop").onclick = async () => {
  $("stop").disabled = true
  try {
    await api(`runs/${run.id}/stop`, { method: "POST" })
    if (run?.state === "running") $("run-note").textContent = "Stopping. Finished episodes are kept."
  } catch (error) { $("run-note").textContent = error.message }
  refresh()
}

$("resume").onclick = async () => {
  $("resume").disabled = true
  try { await api(`runs/${run.id}/resume`, { method: "POST" }) } catch (error) { $("run-note").textContent = error.message }
  refresh()
}

$("again").onclick = async () => {
  const answer = await fetch(`api/runs/${run.id}/files/config.yaml`)
  $("config").value = await answer.text()
  $("example").value = ""
  $("processes").value = run.processes
  $("problems").replaceChildren()
  location.hash = "new"
}

$("start").onsubmit = async event => {
  event.preventDefault()
  const button = $("start").querySelector("button")
  button.disabled = true
  $("problems").replaceChildren()
  try {
    const { id } = await api("runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ config: $("config").value, processes: Number($("processes").value) }) })
    await refresh()
    location.hash = id
  } catch (error) {
    const list = make("ul")
    list.append(...(error.problems ?? [error.message]).map(problem => make("li", problem)))
    $("problems").replaceChildren("The run cannot start:", list)
  }
  button.disabled = false
}

async function showExamples() {
  const examples = await api("examples"), choose = () => { $("config").value = examples.find(e => e.name === $("example").value)?.config ?? $("config").value }
  $("example").append(make("option", "", { value: "" }), ...examples.map(e => make("option", e.name)))
  $("example").onchange = choose
  if (!$("config").value && examples.length) { $("example").value = (examples.find(e => e.name === "reach_human") ?? examples[0]).name; choose() }
}

addForm()
addEventListener("hashchange", showPage)
showExamples().catch(() => {})
refresh().then(showPage)
;(async () => { while (true) { await new Promise(done => setTimeout(done, 2000)); await refresh() } })()
