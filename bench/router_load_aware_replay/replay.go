// Command replay runs the agent sessions measured in #6871 through the Router's
// replica choice and a step-level model of vLLM, to compare placement rules
// without GPUs. The README describes the model, its fit and its limits.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"slices"
)

// engine models vLLM. One step decodes a token for every request past its
// prompt and prefills waiting prompt tokens up to the budget. It takes
// step + prefill*prompt tokens + context*(tokens the decoded requests attend to)
// seconds of GPU time.
type engine struct {
	step, prefill, context float64
	budget, slots, kv      int
	sharedGPU              bool // the replicas share the time of one GPU
}

type load struct {
	replicas, users int
	bypass          int     // requests kept on replica 1 past the Router
	from, until     float64 // when they run; until 0 means to the end
	duration        float64
	scrape          float64
}

func (l load) bypassing(now float64) bool {
	return now >= l.from && (l.until == 0 || now < l.until) && now < l.duration
}

// rule is one placement policy. A keep rule starts from load_aware's choice and
// leaves the session on its last replica when that one's score is not too far
// above: gap is the difference in requests, lost the tokens a move recomputes.
type rule struct {
	name         string
	leastRequest bool
	keep         func(gap, lost int) bool
}

type turn struct {
	prompt, reuse, answer int
	think                 float64
}

type session struct {
	id, next, home, last int // last is what its latest answer left in home's cache
	turns                []turn
}

type request struct {
	session        *session // nil for the bypass load
	turn           turn
	cached         int // prompt tokens served from the prefix cache
	prefilled      int // prompt tokens in the KV cache, cached ones included
	answered       int
	arrival, first float64
}

type prefix struct{ session, tokens int }

type replica struct {
	waiting, running []*request
	idle             []prefix // prefixes of finished requests, least recently used first
	chunk            map[*request]int
	left             float64 // GPU seconds left of the current step, negative when idle
	active           int     // the Router's requests in flight
	scraped          int     // waiting requests at the last scrape
}

func (r *replica) score() int { return r.scraped + r.active }

// makeRoom evicts idle tokens, the end of the least recently used prefix first,
// until need more fit. It never evicts the prefix the request is about to use.
func (r *replica) makeRoom(need, capacity int, q *request) bool {
	over := need - capacity
	for _, p := range r.idle {
		over += p.tokens
	}
	for _, other := range r.running {
		over += other.prefilled + other.answered
	}
	for i := 0; over > 0 && i < len(r.idle); i++ {
		if q.session != nil && r.idle[i].session == q.session.id {
			continue
		}
		cut := min(over, r.idle[i].tokens)
		r.idle[i].tokens -= cut
		over -= cut
	}
	r.idle = slices.DeleteFunc(r.idle, func(p prefix) bool { return p.tokens == 0 })
	return over <= 0
}

// admit moves the first waiting request to the running ones if its prompt fits.
func (r *replica) admit(e engine) *request {
	q := r.waiting[0]
	at := -1
	if q.session != nil {
		at = slices.IndexFunc(r.idle, func(p prefix) bool { return p.session == q.session.id })
	}
	if at >= 0 { // whole 16-token blocks, and always at least one token to compute
		q.cached = min(q.turn.reuse, r.idle[at].tokens, q.turn.prompt-1) / 16 * 16
	}
	if !r.makeRoom(q.turn.prompt-q.cached, e.kv, q) {
		return nil
	}
	if at >= 0 {
		r.idle = slices.DeleteFunc(r.idle, func(p prefix) bool { return p.session == q.session.id })
	}
	q.prefilled = q.cached
	r.waiting, r.running = r.waiting[1:], append(r.running, q)
	return q
}

// begin plans the next step as vLLM does: running requests first, then waiting
// ones while there is a slot and budget.
func (r *replica) begin(e engine) {
	r.chunk = map[*request]int{}
	budget, prompt, attended := e.budget, 0, 0
	prefill := func(q *request) {
		n := min(q.turn.prompt-q.prefilled, budget)
		r.chunk[q] = n
		budget -= n
		prompt += n
		attended += q.prefilled
	}
	for _, q := range r.running {
		if q.prefilled == q.turn.prompt {
			budget--
			attended += q.turn.prompt + q.answered
		}
	}
	for _, q := range r.running {
		if q.prefilled < q.turn.prompt && budget > 0 {
			prefill(q)
		}
	}
	for len(r.waiting) > 0 && len(r.running) < e.slots && budget > 0 {
		q := r.admit(e)
		if q == nil {
			break
		}
		prefill(q)
	}
	if len(r.running) > 0 {
		r.left = e.step + e.prefill*float64(prompt) + e.context*float64(attended)
	}
}

// end applies the finished step and returns the requests it completed.
func (r *replica) end(now float64) (done []*request) {
	r.left = -1
	r.running = slices.DeleteFunc(slices.Clone(r.running), func(q *request) bool {
		q.prefilled += r.chunk[q]
		if q.prefilled < q.turn.prompt {
			return false
		}
		if q.answered++; q.answered == 1 {
			q.first = now
		}
		if q.answered < q.turn.answer {
			return false
		}
		id := -1
		if q.session != nil {
			id = q.session.id
		}
		r.idle = append(r.idle, prefix{id, q.turn.prompt + q.answered})
		done = append(done, q)
		return true
	})
	return done
}

// choose is the Router's pick. Both policies draw as #4986's pickers do.
func choose(replicas []*replica, policy rule, s *session, rnd *rand.Rand) int {
	pick, ties := -1, uint64(1)
	if policy.leastRequest { // two random replicas, the one with fewer requests in flight
		for range 2 {
			i := int(rnd.Uint64() % uint64(len(replicas)))
			if pick < 0 || replicas[i].active < replicas[pick].active {
				pick = i
			}
		}
		return pick
	}
	for i, r := range replicas { // the lowest score, ties at random
		if pick < 0 || r.score() < replicas[pick].score() {
			pick, ties = i, 1
		} else if r.score() == replicas[pick].score() {
			if ties++; rnd.Uint64()%ties == 0 {
				pick = i
			}
		}
	}
	if policy.keep != nil && s.home >= 0 && s.home != pick && policy.keep(replicas[s.home].score()-replicas[pick].score(), s.last) {
		return s.home
	}
	return pick
}

type result struct {
	ttft                       []float64
	reusable, served, computed int
}

type arrival struct {
	at      float64
	session *session
}

type replay struct {
	engine   engine
	load     load
	policy   rule
	workload [][]turn
	rnd      *rand.Rand
	replicas []*replica
	arrivals []arrival
	started  int // sessions so far
	active   int // users in a session
	now      float64
	result   result
}

// startSession gives a free user the next session of the workload.
func (r *replay) startSession(at float64) {
	turns := r.workload[r.started%len(r.workload)]
	r.arrivals = append(r.arrivals, arrival{at, &session{id: r.started, home: -1, turns: turns}})
	r.started++
	r.active++
}

func (r *replay) bypass() {
	q := &request{turn: turn{prompt: 3000 + int(r.rnd.Uint64()%100), answer: 1024}, arrival: r.now}
	r.replicas[0].waiting = append(r.replicas[0].waiting, q)
}

func (r *replay) send(s *session) {
	s.home = choose(r.replicas, r.policy, s, r.rnd)
	target := r.replicas[s.home]
	target.active++
	target.waiting = append(target.waiting, &request{session: s, turn: s.turns[s.next], arrival: r.now})
}

// complete records an answered turn and starts the user's think time, or the
// next session after the last turn.
func (r *replay) complete(from *replica, q *request) {
	from.active--
	r.result.ttft = append(r.result.ttft, q.first-q.arrival)
	r.result.reusable += q.turn.reuse
	r.result.served += q.cached
	r.result.computed += q.turn.prompt - q.cached
	s := q.session
	s.last = q.turn.prompt + q.answered
	if s.next++; s.next < len(s.turns) && r.now < r.load.duration {
		r.arrivals = append(r.arrivals, arrival{r.now + s.turns[s.next].think, s})
		return
	}
	r.active--
	if r.now < r.load.duration {
		r.startSession(r.now)
	}
}

// advance moves the clock to the next event and spends the time on the running
// steps, which slow each other down on a shared GPU.
func (r *replay) advance(next float64) {
	busy := 0
	for _, x := range r.replicas {
		if x.left < 0 && len(x.waiting)+len(x.running) > 0 {
			x.begin(r.engine)
		}
		if x.left >= 0 {
			busy++
		}
	}
	slow := 1.0
	if r.engine.sharedGPU {
		slow = float64(max(busy, 1))
	}
	for _, a := range r.arrivals {
		next = min(next, a.at)
	}
	for _, x := range r.replicas {
		if x.left >= 0 {
			next = min(next, r.now+x.left*slow)
		}
	}
	next = max(next, r.now)
	for _, x := range r.replicas {
		if x.left >= 0 {
			x.left = max(0, x.left-(next-r.now)/slow)
		}
	}
	r.now = next
}

func run(e engine, l load, policy rule, workload [][]turn, seed uint64) result {
	r := &replay{engine: e, load: l, policy: policy, workload: workload, rnd: rand.New(rand.NewPCG(seed, 7))}
	r.rnd.Uint64() // the Router's balancer draws a schedule seed first
	for range l.replicas {
		r.replicas = append(r.replicas, &replica{left: -1})
	}
	for i := range 4 {
		r.startSession(0.01 * float64(i))
	}
	nextScrape, nextUser, bypassed := 0.0, 0.0, 0
	for r.now < l.duration+400 {
		next := nextScrape
		if r.active < l.users && r.now < l.duration {
			next = min(next, nextUser)
		}
		r.advance(next)
		if r.now >= nextScrape {
			for _, x := range r.replicas {
				x.scraped = len(x.waiting)
			}
			nextScrape += l.scrape
			if r.now > l.duration && r.active == 0 {
				break
			}
		}
		for ; bypassed < l.bypass && l.bypassing(r.now); bypassed++ {
			r.bypass()
		}
		if r.now >= nextUser { // the tester adds users one by one
			if r.active < l.users && r.now < l.duration {
				r.startSession(r.now)
			}
			nextUser += 5
		}
		due := r.arrivals
		r.arrivals = nil
		for _, a := range due {
			switch {
			case a.at > r.now:
				r.arrivals = append(r.arrivals, a)
			case r.now >= l.duration:
				r.active--
			default:
				r.send(a.session)
			}
		}
		for _, x := range r.replicas {
			if x.left < 0 || x.left > 1e-9 {
				continue
			}
			for _, q := range x.end(r.now) {
				if q.session != nil {
					r.complete(x, q)
				} else if l.bypassing(r.now) {
					r.bypass()
				} else {
					bypassed--
				}
			}
		}
	}
	return r.result
}

func quantile(values []float64, q float64) float64 {
	sorted := slices.Sorted(slices.Values(values))
	return sorted[min(len(sorted)-1, int(q*float64(len(sorted))))]
}

func mean(values []float64) float64 {
	total := 0.0
	for _, v := range values {
		total += v
	}
	return total / float64(len(values))
}

// column is one metric of a policy, a value for every seed.
type column []float64

// readWorkload reads the sessions. To see how much a session's size matters,
// every small-th one with a follow-up gets a tenth of the tokens, and every
// large-th of the others three times as many.
func readWorkload(path string, small, large int) [][]turn {
	raw, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	var rows [][][4]float64
	if err := json.Unmarshal(raw, &rows); err != nil {
		log.Fatal(err)
	}
	workload := make([][]turn, len(rows))
	for i, row := range rows {
		scale := 1.0
		if len(row) > 1 && small > 0 && i%small == 0 {
			scale = .1
		} else if len(row) > 1 && large > 0 && i%large == 0 {
			scale = 3
		}
		for _, v := range row {
			workload[i] = append(workload[i], turn{max(64, int(v[0]*scale)), int(v[1] * scale), int(v[2]), v[3]})
		}
	}
	return workload
}

func policies() []rule {
	all := []rule{{name: "least_request", leastRequest: true}, {name: "load_aware"}}
	for _, most := range []int{1, 2, 4} {
		all = append(all, rule{name: fmt.Sprintf("keep, gap <= %d", most), keep: func(gap, _ int) bool { return gap <= most }})
	}
	all = append(all, rule{name: "keep, always", keep: func(int, int) bool { return true }})
	for _, worth := range []int{4000, 8000, 16000} {
		all = append(all, rule{name: fmt.Sprintf("keep, gap*%dk <= lost", worth/1000), keep: func(gap, lost int) bool { return gap*worth <= lost }})
	}
	return all
}

func main() {
	var e engine
	var l load
	path := flag.String("sessions", "bench/router_load_aware_replay/sessions.json", "sessions: a list of turns [prompt, reusable, answer tokens, think seconds]")
	seeds := flag.Int("seeds", 60, "runs per policy, each from another place in the workload")
	inOrder := flag.Bool("in-order", false, "start every run with the first session, as the record did")
	step := flag.Float64("step-ms", 4, "fixed time of an engine step")
	prefill := flag.Float64("prefill", 8000, "prompt tokens computed per second")
	context := flag.Float64("context-us", .5, "time per token a decoded request attends to")
	flag.IntVar(&e.budget, "budget", 8192, "tokens per step")
	flag.IntVar(&e.slots, "slots", 4, "running requests per replica")
	flag.IntVar(&e.kv, "kv", 224695, "KV cache tokens per replica")
	flag.BoolVar(&e.sharedGPU, "shared-gpu", false, "let the replicas share one GPU, as in the measured runs")
	flag.IntVar(&l.replicas, "replicas", 2, "replicas")
	flag.IntVar(&l.users, "users", 14, "users with a session at a time")
	flag.IntVar(&l.bypass, "bypass", 0, "requests kept on replica 1 past the Router")
	flag.Float64Var(&l.from, "from", 0, "start of the bypass load, seconds")
	flag.Float64Var(&l.until, "until", 0, "end of the bypass load, 0 for the end of the run")
	small := flag.Int("small-every", 0, "give every n-th session with follow-ups a tenth of the tokens")
	large := flag.Int("large-every", 0, "give every n-th of the others three times the tokens")
	flag.Parse()
	e.step, e.prefill, e.context = *step/1000, 1 / *prefill, *context/1e6
	l.duration, l.scrape = 1200, 2
	workload := readWorkload(*path, *small, *large)

	fmt.Println("| policy | turns | mean TTFT | against load_aware | better in | p50 | p90 | prefix served | prompt tokens computed |")
	fmt.Println("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	table := map[string][]column{}
	var order []string
	for _, policy := range policies() {
		columns := make([]column, 6)
		for seed := 1; seed <= *seeds; seed++ {
			at := 0
			if !*inOrder {
				at = seed * 53 % len(workload)
			}
			r := run(e, l, policy, slices.Concat(workload[at:], workload[:at]), uint64(seed))
			for i, v := range []float64{
				float64(len(r.ttft)), mean(r.ttft), quantile(r.ttft, .5), quantile(r.ttft, .9),
				float64(r.served) / float64(r.reusable), float64(r.computed) / 1e6,
			} {
				columns[i] = append(columns[i], v)
			}
		}
		table[policy.name] = columns
		order = append(order, policy.name)
	}
	for _, name := range order {
		c, base := table[name], table["load_aware"][1]
		change, better := make([]float64, *seeds), 0
		for s := range change {
			if change[s] = c[1][s]/base[s] - 1; change[s] < 0 {
				better++
			}
		}
		m := func(i int) float64 { return quantile(c[i], .5) }
		fmt.Printf("| %s | %.0f | %.1f s | %+.0f%% | %d of %d | %.1f s | %.1f s | %.0f%% | %.2f M |\n",
			name, m(0), m(1), 100*math.Round(100*quantile(change, .5))/100, better, *seeds, m(2), m(3), 100*m(4), m(5))
	}
}
