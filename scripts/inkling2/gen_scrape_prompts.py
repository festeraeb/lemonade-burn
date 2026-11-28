#!/usr/bin/env python3
"""Deterministic generator for scrape_prompts.jsonl (200 requests for the Inkling-2-Mini routing scrape).

    python3 gen_scrape_prompts.py [out.jsonl]      # default: scrape_prompts.jsonl next to this file

The committed scrape_prompts.jsonl is this script's exact output (no randomness beyond the fixed seeds
below, no clock, no network). Layout of the 200 lines, in this order:
    60 chat   (c-001..c-060): questions and tasks in several languages, a few with a system prompt or a
                              second turn
    60 code   (k-001..k-060): write / fix / explain / review tasks in a dozen languages
    40 tool   (t-001..t-040): OpenAI-style tools plus a user request; 8 carry an earlier tool round trip
    40 long   (l-001..l-040): >= 1500 words of supplied synthetic text (fictional names only, no real
                              people's data) followed by a question about it
Each line: {"id", "class", "messages", ["tools"]}.
"""
import json
import os
import random
import sys

# ----------------------------------------------------------------------------------------------- chat

CHAT = [
    "Explain in a short paragraph why the sky is blue at noon but red near sunset.",
    "I have two hours on a layover in Lisbon. Suggest a plan that includes a proper lunch and does not risk missing my flight.",
    "What is the difference between a mortgage with a fixed rate and one with a variable rate? Keep it practical, and mention one situation where each is the better choice.",
    "Write a limerick about a cat who learns to use a spreadsheet.",
    "Explique-moi simplement comment fonctionne une pompe à chaleur, comme si j'avais douze ans.",
    "¿Cuáles son las diferencias principales entre el subjuntivo y el indicativo en español? Dame tres ejemplos de cada uno.",
    "Fasse in fünf Sätzen zusammen, warum der Rhein historisch für den Handel in Europa so wichtig war.",
    "日本の四季それぞれに合う家庭料理を一つずつ挙げて、簡単に説明してください。",
    "Quais são as vantagens e desvantagens de trabalhar remotamente para uma equipe pequena? Responda em português do Brasil.",
    "Spiegami la differenza tra 'essere' e 'stare' in italiano con degli esempi quotidiani.",
    "请用通俗的语言解释一下什么是通货膨胀,以及它为什么会影响普通家庭的购买力。",
    "My sourdough starter smells like nail polish remover. Is it dead, and what should I do?",
    "Give me a one-week beginner running plan for someone who has not exercised in two years. Be honest about what is realistic.",
    "Describe how a bill becomes law in a parliamentary system, then contrast it with a presidential system in three bullet points.",
    "What happens physically when you crack your knuckles? Is it harmful?",
    "I need to tell my landlord the heating has been broken for ten days. Draft a firm but polite email.",
    "Compare the Roman and Han empires in terms of how they administered distant provinces.",
    "Summarise the plot of Hamlet as if it were a workplace dispute at a mid-sized company.",
    "Why do some people get motion sickness while reading in a car and others do not?",
    "Suggest five names for a small bakery that specialises in rye bread, and say what each one signals to customers.",
    "What is the Monty Hall problem, and why do people find the answer so counterintuitive?",
    "Write a short bedtime story about a lighthouse keeper's dog who is afraid of the dark.",
    "How do vaccines train the immune system? Explain B cells and T cells without drowning me in jargon.",
    "Give me a checklist for the first week in a new managerial role when I have inherited a team I did not choose.",
    "Translate into English and then explain the idiom: 'Wer den Pfennig nicht ehrt, ist des Talers nicht wert.'",
    "What are the main trade-offs between buying a used electric car and a new one?",
    "Explain the rules of cricket to someone who only knows baseball. Focus on what is genuinely different.",
    "I want to learn to read music. Where should I start, and how long until I can play a simple melody on piano?",
    "Write a haiku sequence of three poems about the morning commute on a crowded tram.",
    "How does a refrigerator keep food cold if heat only flows from hot to cold? Explain the cycle step by step.",
    "What are good arguments for and against a four-day work week? Present both sides fairly and then say which evidence you find strongest.",
    "Describe three common logical fallacies with an everyday example of each.",
    "Wie schreibt man eine gute Kündigung für ein Mietverhältnis? Gib mir eine Vorlage mit Platzhaltern.",
    "Pourquoi les avions volent-ils plus haut en croisière que les hélicoptères ? Donne une réponse concise.",
    "How do I politely decline a wedding invitation from a coworker I barely know?",
    "Tell me about the water cycle, but write it as a dialogue between a raindrop and a cloud.",
    "What does 'compound interest' really mean? Show me with numbers: 1000 units at 5 percent for 10 years.",
    "Explain what a black hole's event horizon is, and why nothing, not even light, can come back out.",
    "¿Me puedes recomendar una rutina de estiramientos de diez minutos para alguien que pasa el día sentado frente al ordenador?",
    "Draft a short toast for my sister's graduation. She studied marine biology and is afraid of public speaking.",
    "What are the main differences between stoicism and epicureanism? Answer in about 150 words.",
    "I am planning a vegetable garden on a north-facing balcony. Which plants have a realistic chance?",
    "Brainstorm ten icebreaker questions for a remote team meeting that are not cringe.",
    "How does GPS work, and why do the satellites need to account for relativity?",
    "Write the opening paragraph of a mystery novel set in a mountain monastery during a snowstorm.",
    "Jelaskan dengan singkat perbedaan antara iklim dan cuaca, lalu berikan satu contoh untuk masing-masing.",
    "If I flip a fair coin ten times, what is the probability of getting exactly six heads? Show the calculation.",
    "What should I consider when choosing between a standing desk and an ergonomic chair for back pain?",
    "Explain how the Dutch auction works and where it is used in practice.",
    "Mi hijo de cinco años miente cuando le preguntan si ha terminado la comida. ¿Cómo debería reaccionar?",
    "Give me a balanced overview of nuclear power: safety, cost, waste, and its role next to wind and solar.",
    "What is the best way to memorise a long speech in two days? I have never done it before.",
    "Write a polite but assertive reply to a client who has asked for a third round of free revisions.",
    "How do tides work? Why are there usually two high tides per day and not one?",
    "Haz un resumen de la Revolución Industrial en cinco puntos, con un énfasis en sus consecuencias sociales.",
    "I keep procrastinating on a dissertation chapter. Suggest a concrete two-week structure that is not just 'be disciplined'.",
    "What is the difference between a virus and a bacterium, and why do antibiotics not work on viruses?",
    "Plan a three-course vegetarian dinner for six people, one of whom is allergic to tree nuts. Include timings.",
    "Explain Zeno's paradox of Achilles and the tortoise, and how calculus resolves it.",
    "Pretend you are a museum guide in the year 2300 describing an ordinary smartphone to a school group.",
]

CHAT_SYSTEM = {
    4: "You are a friendly science teacher who answers in French.",
    12: "You are a cautious fitness coach. Never give medical advice beyond general guidance.",
    20: "You are a branding consultant. Keep answers practical and brief.",
    33: "You are a patient personal-finance tutor.",
    45: "You are a concise assistant. Use at most five sentences per answer.",
}

CHAT_FOLLOWUP = {
    2: ("Thanks. Can you also add what happens to each option if interest rates drop by two points?"),
    16: ("Good. Now do the same comparison, but only for taxation."),
    27: ("What would you do differently if I only had fifteen minutes a day?"),
    38: ("Make it shorter, and add one joke."),
}

# ----------------------------------------------------------------------------------------------- code

CODE = [
    "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns them sorted. Include three pytest tests, one for an empty list.",
    "Implement a thread-safe bounded blocking queue in Java using ReentrantLock and Condition. Explain why signalAll is or is not needed.",
    "In Rust, write `fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` that merges two sorted slices without calling sort, plus unit tests.",
    "Write a C function that reverses a singly linked list in place and a main() that builds a list of five nodes, reverses it, prints it and frees it.",
    "Here is a Go function that sometimes deadlocks. Find the bug and fix it:\n\n```go\nfunc worker(jobs <-chan int, results chan<- int) {\n    for j := range jobs {\n        results <- j * 2\n    }\n}\nfunc main() {\n    jobs := make(chan int)\n    results := make(chan int)\n    go worker(jobs, results)\n    for i := 0; i < 5; i++ {\n        jobs <- i\n    }\n    close(jobs)\n    for i := 0; i < 5; i++ {\n        fmt.Println(<-results)\n    }\n}\n```",
    "Write a SQL query for PostgreSQL that returns, for each customer, their most recent order and the number of days since the previous order. Tables: customers(id, name), orders(id, customer_id, placed_at, total).",
    "Write a Bash script that takes a directory and prints the five largest files under it, human-readable sizes, handling spaces in file names.",
    "Explain what this TypeScript type does and give an example of using it:\n\n```ts\ntype DeepReadonly<T> = T extends (infer U)[] ? ReadonlyArray<DeepReadonly<U>> : T extends object ? { readonly [K in keyof T]: DeepReadonly<T[K]> } : T;\n```",
    "Implement an LRU cache in C++17 with O(1) get and put using std::list and std::unordered_map. Template it on key and value.",
    "Write a Python generator that yields the first n rows of Pascal's triangle, then use it to print the triangle centered.",
    "Review this Python for bugs and style problems, then show a corrected version:\n\n```python\ndef avg(l=[]):\n    total = 0\n    for i in range(len(l)):\n        total = total + l[i]\n    return total / len(l)\n\ndef add(x, acc=[]):\n    acc.append(x)\n    return acc\n```",
    "Write a Haskell function that computes the n-th Fibonacci number in O(log n) using matrix exponentiation with a small Matrix type of your own.",
    "Write a PowerShell one-liner and then a short script that lists the ten processes using the most memory, with names and megabytes, as a table.",
    "Implement binary search in Kotlin as an extension function on List<Int> returning the insertion point when the value is absent. Explain the loop invariant.",
    "Write a JavaScript function `debounce(fn, ms)` with a `.cancel()` method and a `.flush()` method, and explain a pitfall with `this`.",
    "Write a regular expression that validates a simple ISO 8601 date (YYYY-MM-DD) including month lengths but ignoring leap years, and test it against five cases in Python.",
    "Convert this nested callback code into async/await and explain the error-handling difference:\n\n```js\nfs.readFile('a.json', (e, a) => {\n  if (e) return cb(e);\n  fs.readFile('b.json', (e2, b) => {\n    if (e2) return cb(e2);\n    cb(null, Object.assign(JSON.parse(a), JSON.parse(b)));\n  });\n});\n```",
    "Write a Lua function that deep-copies a table including cycles, using a seen-map.",
    "Write a Rust program that reads lines from stdin and prints the number of distinct words, case-insensitively, using a HashSet. Handle invalid UTF-8 gracefully.",
    "Explain the difference between `==` and `is` in Python with an example that surprises beginners, including small integer caching.",
    "Implement Dijkstra's algorithm in Python using heapq, taking a dict-of-dicts adjacency map, returning distances and a predecessor map.",
    "Write a C++ RAII wrapper around a FILE* that is move-only, and show how it prevents a leak when an exception is thrown.",
    "Write a Dockerfile for a small Flask app with a non-root user and a multi-stage build, and explain each stage in one line.",
    "Why does this Java snippet print false, and how would you fix it?\n\n```java\nInteger a = 1000, b = 1000;\nSystem.out.println(a == b);\n```",
    "Write unit tests with Jest for a function `slugify(str)` that lowercases, trims and replaces runs of non-alphanumerics with a single dash. Include unicode edge cases.",
    "Write a SQL migration that adds a nullable `deleted_at` timestamp column to a large table without locking it for long in PostgreSQL, and explain the steps.",
    "Implement a trie in Go with Insert, Search and a method returning all words with a given prefix.",
    "Write a Python script using argparse that renames all `.jpeg` files in a folder to `.jpg`, with a `--dry-run` flag and a collision check.",
    "Explain Rust's borrow checker error E0502 using this snippet and show two ways to fix it:\n\n```rust\nlet mut v = vec![1, 2, 3];\nlet first = &v[0];\nv.push(4);\nprintln!(\"{}\", first);\n```",
    "Write a Makefile for a C project with src/, include/ and build/ directories that tracks header dependencies and builds both a static library and a test binary.",
    "Implement a rate limiter using the token-bucket algorithm in Python, thread-safe, with an injectable clock for tests.",
    "Write an awk program that sums the third column of a CSV file grouped by the first column, ignoring the header.",
    "Describe how you would find a memory leak in a long-running Node.js service. List the tools and what each output looks like.",
    "Write a C# method using LINQ that groups a list of employees by department and returns the top two earners per department.",
    "Implement quicksort in Python with a random pivot and in-place partitioning; explain its worst case and how random pivots help.",
    "Write a Rust trait `Shape` with area and perimeter, implement it for Circle and Rect, and write a function that returns the largest shape by area from a Vec<Box<dyn Shape>>.",
    "Write a Python decorator `retry(times, exceptions, backoff)` with exponential backoff and a test that uses a flaky function.",
    "Write a Kubernetes Deployment and Service YAML for an nginx app with three replicas, readiness probe, and resource limits.",
    "Explain what a data race is in C++, show a minimal example, and fix it twice: once with std::mutex and once with std::atomic.",
    "Here is a slow Python loop. Rewrite it with NumPy and explain the speedup:\n\n```python\ndef dist(points, c):\n    out = []\n    for p in points:\n        s = 0\n        for a, b in zip(p, c):\n            s += (a - b) ** 2\n        out.append(s ** 0.5)\n    return out\n```",
    "Write a Zig function that parses an unsigned decimal integer from a byte slice with overflow checks and returns an error union.",
    "Write a git command sequence to split the last three commits of a branch into a new branch, leaving the original branch at its previous state, and explain what each command does.",
    "Implement the Levenshtein edit distance in Go with O(min(m,n)) memory.",
    "Write a Swift struct representing a 2D vector with operator overloads for +, - and scalar *, and a test using XCTest.",
    "Explain the difference between processes, threads and coroutines, using Python's multiprocessing, threading and asyncio for a CPU-bound and an IO-bound example each.",
    "Write a tiny recursive descent parser in Python for arithmetic expressions with +, -, *, / and parentheses, returning a result. Include operator precedence.",
    "Write a shell function `retry` that reruns a command up to N times with a sleep between attempts and preserves the final exit code.",
    "Find the bug in this SQL and explain why it returns too many rows:\n\n```sql\nSELECT c.name, COUNT(*)\nFROM customers c\nJOIN orders o ON o.customer_id = c.id\nJOIN order_items i ON i.order_id = o.id\nGROUP BY c.name;\n```\nwhere the intent is to count orders per customer.",
    "Write a Rust function using iterators that takes a &str of space-separated integers and returns the sum of the even ones, ignoring tokens that fail to parse.",
    "Implement a simple event emitter class in TypeScript with typed event names and payloads, supporting on, off and once.",
    "Write a C program that uses mmap to read a file and counts the newline characters, with error handling for empty files.",
    "Show how to implement a union-find (disjoint set) data structure in Python with path compression and union by rank, and use it to count connected components of a graph.",
    "Write a Python function that validates a Sudoku board (9x9, strings with '.' for empty) and explain its complexity.",
    "Write a Rust async function using tokio that fetches three URLs concurrently with a timeout of two seconds each and returns whichever results arrived.",
    "Explain what the following C++ prints and why:\n\n```cpp\nint x = 5;\nauto f = [x]() mutable { return ++x; };\nstd::cout << f() << f() << x << std::endl;\n```",
    "Refactor this function to remove the nested conditionals and explain the change:\n\n```python\ndef price(user, item):\n    if user is not None:\n        if user.active:\n            if item.in_stock:\n                if user.vip:\n                    return item.price * 0.9\n                else:\n                    return item.price\n            else:\n                return None\n        else:\n            return None\n    else:\n        return None\n```",
    "Write a minimal HTTP server in Go that serves static files from ./public and a /healthz endpoint returning JSON with uptime in seconds.",
    "Implement merge sort for a singly linked list in C++ in O(n log n) time and O(log n) stack space.",
    "Explain the CAP theorem and then write a short pseudocode example for a read path that chooses availability over consistency.",
    "Write a Python dataclass for a 3D point with validation in __post_init__, ordering, and a classmethod that parses 'x,y,z' strings.",
]

# ----------------------------------------------------------------------------------------------- tools


def fn(name, description, props, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
N = {"type": "number"}
I = {"type": "integer"}
B = {"type": "boolean"}


def en(desc, *vals):
    return {"type": "string", "description": desc, "enum": list(vals)}


def sd(desc):
    return {"type": "string", "description": desc}


T_WEATHER = fn("get_weather", "Current weather or a forecast for a city.",
               {"city": sd("City name"), "units": en("Temperature units", "celsius", "fahrenheit"),
                "days_ahead": {"type": "integer", "description": "0 for today"}}, ["city"])
T_SEARCH = fn("web_search", "Search the web and return the top results.",
              {"query": sd("Search query"), "max_results": I}, ["query"])
T_CAL_ADD = fn("calendar_create_event", "Create a calendar event.",
               {"title": S, "start": sd("ISO 8601 start time"), "duration_minutes": I,
                "attendees": {"type": "array", "items": S}}, ["title", "start"])
T_CAL_LIST = fn("calendar_list_events", "List calendar events in a date range.",
                {"from": sd("ISO date"), "to": sd("ISO date")}, ["from", "to"])
T_EMAIL = fn("send_email", "Send an email.",
             {"to": {"type": "array", "items": S}, "subject": S, "body": S}, ["to", "subject", "body"])
T_FILE_READ = fn("read_file", "Read a text file from the workspace.", {"path": S}, ["path"])
T_FILE_WRITE = fn("write_file", "Write text to a file in the workspace.", {"path": S, "content": S}, ["path", "content"])
T_SHELL = fn("run_shell", "Run a shell command and return its output.", {"command": S, "timeout_s": I}, ["command"])
T_SQL = fn("run_sql", "Run a read-only SQL query on the analytics database.", {"query": S, "limit": I}, ["query"])
T_CALC = fn("calculate", "Evaluate an arithmetic expression.", {"expression": S}, ["expression"])
T_CONVERT = fn("convert_currency", "Convert an amount between currencies at the latest rate.",
               {"amount": N, "from": sd("ISO 4217 code"), "to": sd("ISO 4217 code")}, ["amount", "from", "to"])
T_TRANSLATE = fn("translate_text", "Translate text into a target language.",
                 {"text": S, "target_language": sd("Language name or code"), "source_language": S}, ["text", "target_language"])
T_STOCK = fn("get_stock_quote", "Latest quote for a ticker symbol.", {"ticker": S}, ["ticker"])
T_TIMER = fn("set_timer", "Set a countdown timer.", {"seconds": I, "label": S}, ["seconds"])
T_MUSIC = fn("play_music", "Play a track, album or playlist.",
             {"query": S, "shuffle": B, "volume": {"type": "integer", "minimum": 0, "maximum": 100}}, ["query"])
T_TODO_ADD = fn("todo_add", "Add an item to the to-do list.",
                {"text": S, "due": sd("ISO date"), "priority": en("Priority", "low", "normal", "high")}, ["text"])
T_TODO_LIST = fn("todo_list", "List open to-do items.", {"filter": en("Filter", "all", "overdue", "today")}, [])
T_MAPS = fn("route_plan", "Plan a route between two places.",
            {"origin": S, "destination": S, "mode": en("Travel mode", "drive", "walk", "bike", "transit")}, ["origin", "destination"])
T_RESTAURANT = fn("find_restaurants", "Find restaurants near a location.",
                  {"location": S, "cuisine": S, "max_price_level": {"type": "integer", "minimum": 1, "maximum": 4},
                   "open_now": B}, ["location"])
T_BOOK = fn("book_table", "Book a restaurant table.",
            {"restaurant_id": S, "party_size": I, "time": sd("ISO 8601 date-time")}, ["restaurant_id", "party_size", "time"])
T_GIT = fn("git_log", "Show recent commits of a repository.", {"repo": S, "n": I, "author": S}, ["repo"])
T_TICKET = fn("create_ticket", "Create an issue-tracker ticket.",
              {"title": S, "description": S, "labels": {"type": "array", "items": S},
               "severity": en("Severity", "minor", "major", "critical")}, ["title", "description"])
T_HOME = fn("set_thermostat", "Set the home thermostat.", {"room": S, "celsius": N, "mode": en("Mode", "heat", "cool", "auto")}, ["celsius"])
T_NEWS = fn("get_news", "Latest headlines for a topic.", {"topic": S, "language": S, "count": I}, ["topic"])
T_UNITS = fn("convert_units", "Convert a value between units.", {"value": N, "from_unit": S, "to_unit": S}, ["value", "from_unit", "to_unit"])
T_DICT = fn("define_word", "Dictionary definition of a word.", {"word": S, "language": S}, ["word"])
T_FLIGHT = fn("search_flights", "Search flights.",
              {"origin": sd("IATA code"), "destination": sd("IATA code"), "date": sd("ISO date"),
               "passengers": I, "cabin": en("Cabin", "economy", "premium", "business")}, ["origin", "destination", "date"])

# (user request, tools offered, optional prior round (call name, args, result text))
TOOLS_CASES = [
    ("What's the weather in Lisbon tomorrow? Celsius please.", [T_WEATHER, T_SEARCH, T_CALC], None),
    ("Put a 45 minute design review on my calendar next Tuesday at 14:00 with ana@example.org and bo@example.org.", [T_CAL_ADD, T_CAL_LIST, T_EMAIL], None),
    ("How much is 2,350 Swiss francs in Japanese yen right now?", [T_CONVERT, T_CALC, T_STOCK], None),
    ("Run `df -h` on the build box and tell me which mount is fullest.", [T_SHELL, T_FILE_READ, T_FILE_WRITE], None),
    ("Translate 'Where is the nearest pharmacy?' into Turkish.", [T_TRANSLATE, T_DICT, T_SEARCH], None),
    ("Is NVDA up or down today?", [T_STOCK, T_NEWS, T_SEARCH], None),
    ("Set a 12 minute timer called 'pasta'.", [T_TIMER, T_TODO_ADD, T_MUSIC], None),
    ("Play something calm, quietly, nothing with lyrics.", [T_MUSIC, T_TIMER, T_HOME], None),
    ("Remind me to renew the car insurance by 30 November, high priority.", [T_TODO_ADD, T_TODO_LIST, T_CAL_ADD], None),
    ("What's still overdue on my list?", [T_TODO_LIST, T_TODO_ADD, T_CAL_LIST], None),
    ("How do I get from Gare du Nord to the Louvre without driving?", [T_MAPS, T_RESTAURANT, T_WEATHER], None),
    ("Find cheap vegetarian places near Kreuzberg that are open now.", [T_RESTAURANT, T_BOOK, T_MAPS], None),
    ("Who committed to the repo `hearth` in the last five commits?", [T_GIT, T_SHELL, T_TICKET], None),
    ("Open a critical ticket: the nightly export job has failed three nights in a row, with no error in the logs. Label it data and ops.", [T_TICKET, T_EMAIL, T_GIT], None),
    ("Make the bedroom 19 degrees, heating mode.", [T_HOME, T_WEATHER, T_TIMER], None),
    ("Any news about the Mars sample return mission?", [T_NEWS, T_SEARCH, T_DICT], None),
    ("Convert 72 inches to centimetres.", [T_UNITS, T_CALC, T_CONVERT], None),
    ("Add a lunch with Dana at noon on Thursday and email her the address 'Kestrel Bay Quay 4'.", [T_CAL_ADD, T_EMAIL, T_MAPS], None),
    ("Look up the definition of 'sonder' and then translate it into Spanish.", [T_DICT, T_TRANSLATE, T_SEARCH], None),
    ("Is it warmer in Oslo or Madrid today? Use Fahrenheit.", [T_WEATHER, T_UNITS, T_SEARCH], None),
    ("What does 'petrichor' mean?", [T_DICT, T_SEARCH, T_TRANSLATE], None),
    ("Find me an economy flight from OSL to LIS on 14 March for two people.", [T_FLIGHT, T_CAL_ADD, T_WEATHER], None),
    ("Compute (17.5 * 3.2) - 44 / 8.", [T_CALC, T_UNITS, T_SQL], None),
    ("Show the ten biggest customers by revenue in the last quarter. Table: sales(customer, amount, day).", [T_SQL, T_FILE_READ, T_CALC], None),
    ("Read config/settings.toml and then tell me what port the service listens on.", [T_FILE_READ, T_FILE_WRITE, T_SHELL], None),
    ("Save a file notes/standup.md containing 'Done: schema, Next: API, Blocked: none'.", [T_FILE_WRITE, T_FILE_READ, T_TODO_ADD], None),
    ("Mail the team (dev@example.org) a short note that Friday's release is moved to Monday.", [T_EMAIL, T_CAL_LIST, T_TICKET], None),
    ("What do I have on between 2 and 6 June?", [T_CAL_LIST, T_CAL_ADD, T_TODO_LIST], None),
    ("Search for the current record for the men's marathon and give me the source.", [T_SEARCH, T_NEWS, T_DICT], None),
    ("Translate this paragraph into German and then into Polish: 'The meeting has been postponed because the room is unavailable.'", [T_TRANSLATE, T_EMAIL, T_DICT], None),
    ("Plan a bike route from the harbour to the botanical garden in Goteborg.", [T_MAPS, T_WEATHER, T_RESTAURANT], None),
    ("I need a table for four tonight at 19:30 — pick any good Italian place close to Alexanderplatz.", [T_RESTAURANT, T_BOOK, T_MAPS], None),
    # eight with an earlier tool round trip
    ("Thanks. And what about the day after?", [T_WEATHER, T_SEARCH, T_CALC],
     ("get_weather", {"city": "Porto", "units": "celsius", "days_ahead": 1}, "Porto, tomorrow: 17 C, light rain, wind 12 km/h NW.")),
    ("Book the first one for three people at 20:00 on Friday.", [T_RESTAURANT, T_BOOK, T_MAPS],
     ("find_restaurants", {"location": "Mitte, Berlin", "cuisine": "thai"}, "[{\"id\":\"r-4471\",\"name\":\"Lotus Garden\",\"price_level\":2},{\"id\":\"r-9120\",\"name\":\"Baan Rim\",\"price_level\":3}]")),
    ("Now add the total to my to-do list as a payment reminder due next week.", [T_TODO_ADD, T_CALC, T_EMAIL],
     ("calculate", {"expression": "249.90 + 18.50 + 7.25"}, "275.65")),
    ("Open a ticket for that failure.", [T_TICKET, T_SHELL, T_EMAIL],
     ("run_shell", {"command": "tail -n 3 /var/log/backup.log"}, "2026-11-02 03:00:11 backup start\n2026-11-02 03:00:19 ERROR: target volume read-only\n2026-11-02 03:00:19 backup aborted")),
    ("And the same in Japanese yen.", [T_CONVERT, T_CALC, T_STOCK],
     ("convert_currency", {"amount": 480, "from": "EUR", "to": "USD"}, "480 EUR = 521.04 USD (rate 1.0855)")),
    ("Which of those is the latest?", [T_GIT, T_SHELL, T_TICKET],
     ("git_log", {"repo": "orchard", "n": 3}, "e41c9a2 fix cache key (Ines, 2026-11-20)\n77be310 add retry (Ola, 2026-11-18)\nb02d6ff bump deps (Ola, 2026-11-11)")),
    ("Email that summary to the finance team.", [T_EMAIL, T_FILE_READ, T_CAL_LIST],
     ("read_file", {"path": "reports/q3-summary.txt"}, "Q3: revenue 4.2M (+6%), costs 3.1M (+2%), net margin 26%. Two open risks: supplier delays, FX exposure.")),
    ("Is that earlier than my first meeting that day?", [T_CAL_LIST, T_FLIGHT, T_CAL_ADD],
     ("search_flights", {"origin": "ARN", "destination": "CPH", "date": "2026-12-04"}, "Cheapest: 07:10 -> 08:15 (SK 403), 112 EUR. Next: 09:40 -> 10:45 (SK 405), 98 EUR.")),
]

TOOL_SYSTEM = {
    3: "You are a helpful assistant with access to tools. Call a tool when it helps; otherwise answer directly.",
    12: "You are an operations assistant. Prefer the most specific tool.",
    22: "Use tools to act, and keep final answers short.",
}


# ----------------------------------------------------------------------------------------------- long context
# Each document is built from per-genre entry templates and word banks, seeded per document. All names are
# invented. The text is repetitive in shape by design (it is a routing probe, not literature) but entries
# differ in names, numbers, places and wording so the 40 documents are not near-duplicates.

FIRST = ["Aldo", "Bree", "Cato", "Dunya", "Elio", "Fenna", "Gaspar", "Hana", "Ilsa", "Joss", "Kemal", "Lior", "Maren", "Nuno",
         "Orla", "Pavel", "Quill", "Rosa", "Soren", "Tamsin", "Ulla", "Viggo", "Wren", "Xavi", "Yara", "Zeke", "Amara", "Bruno",
         "Cleo", "Dov", "Esme", "Faris", "Greta", "Hugo", "Isidro", "Jana", "Kofi", "Lena", "Mateo", "Noor"]
LAST = ["Ashdown", "Bellweather", "Corrigan", "Dovrenko", "Eastlake", "Fairbrook", "Grimaldi", "Halvorsen", "Ibarra", "Jorgensen",
        "Kowalczyk", "Lindqvist", "Marchetti", "Nakagawa", "Okonkwo", "Pemberton", "Quintero", "Rasmussen", "Sandoval", "Thackeray",
        "Underhill", "Vasquez", "Whitcombe", "Yamamoto", "Zielinski", "Abernathy", "Brandt", "Castellan", "Delacroix", "Engstrom"]
PLACES = ["Marrow Point", "Eldersby", "Port Calloway", "the Tessel valley", "Northgate Yard", "Brindle Cross", "Kestrel Bay",
          "Low Harrow", "the Ostrava annex", "Fennick Wharf", "Saltmere", "Upper Dunmoor", "the Corvane depot", "Grey Haven",
          "Wickham Locks", "the Anselm campus", "Oldfield Row", "Tarn Hollow", "Silvermouth", "Ravenscar Hill"]
SYSTEMS = ["the ingest queue", "the billing exporter", "the session cache", "the label printer service", "the route optimiser",
           "the badge reader gateway", "the nightly reconciler", "the thumbnail worker", "the notification relay", "the sensor hub",
           "the search indexer", "the payroll batch", "the inventory sync", "the forecast model", "the audit logger"]
VERBS_FAIL = ["stalled", "returned stale results", "ran out of file handles", "dropped messages", "looped on a retry", "reported the wrong totals",
              "timed out under light load", "refused new connections", "restarted twice an hour", "wrote duplicate rows"]
CAUSES = ["a certificate that expired over the weekend", "a clock skew of nearly four minutes", "a config key renamed without a migration",
          "a disk that filled with rotated logs", "a dependency upgrade that changed a default timeout", "a cron job that overlapped with itself",
          "a firewall rule applied to the wrong subnet", "an unbounded in-memory map", "a partner API that began paginating",
          "a locale setting that changed the decimal separator"]
FIXES = ["roll back the change", "rotate the certificate and add an expiry alert", "pin the dependency and add a regression test",
         "raise the limit and cap the map", "serialise the job with a lock file", "move the rule to the correct subnet",
         "add a migration and a startup check", "switch to explicit pagination handling", "force a locale in the service unit",
         "free the disk and add a retention policy"]
ADJ = ["quiet", "stubborn", "cheerful", "tentative", "meticulous", "sceptical", "restless", "generous", "careful", "weathered",
       "unhurried", "wry", "earnest", "brisk", "patient", "thoughtful"]
FOODS = ["barley", "smoked trout", "pickled beetroot", "fennel", "lentils", "brown butter", "sour cherries", "rye crumbs", "leeks",
         "preserved lemon", "hazelnuts", "buttermilk", "wild garlic", "quince", "mussels", "fresh curd", "caraway", "celeriac"]
METHODS = ["roast slowly", "poach gently", "char over a very hot pan", "ferment for two days", "fold in at the last moment",
           "braise until it yields", "cure overnight", "toast until fragrant", "rest under a cloth", "simmer without a lid"]
FIELDS = ["soil microbiology", "urban heat islands", "battery ageing", "bird migration timing", "coastal erosion",
          "sleep and memory", "traffic signal control", "wheat rust resistance", "glacier mass balance", "pollinator networks",
          "language acquisition in infants", "bridge fatigue", "tidal turbine wear", "wildfire smoke dispersion"]
FINDINGS = ["effects smaller than first reported", "a strong seasonal pattern", "no benefit beyond the second year",
            "a threshold near the median value", "high variance between sites", "a reversal in the final quarter",
            "agreement with the older model only below a critical load", "sensitivity to the choice of baseline"]
CLAUSES = ["delivery window", "liability cap", "notice period", "data retention", "service credits", "audit access",
           "subcontracting", "force majeure", "price indexation", "confidentiality", "termination for convenience", "acceptance testing"]
PRODUCTS = ["Lantern", "Quarry", "Birch", "Tidewater", "Compass", "Harbor", "Meridian", "Kiln", "Orchard", "Pylon", "Saffron", "Trellis"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def person(r):
    return "%s %s" % (r.choice(FIRST), r.choice(LAST))


def sentence_case(s):
    return s[0].upper() + s[1:]


def g_incident(r, i):
    who, sysn, place = person(r), r.choice(SYSTEMS), r.choice(PLACES)
    k = r.randrange(len(VERBS_FAIL))
    return ("Incident %d-%02d. On %d %s at %02d:%02d, %s at %s %s. %s took the page and found %s. "
            "For about %d minutes %d users saw errors; the on-call notes record a %s mood on the bridge call. "
            "The immediate step was to %s, after which the error rate fell from %d percent to under %d percent. "
            "The follow-up actions are an alert on the %s, a written runbook entry, and a review in %d weeks. "
            "Open question: whether %s should also be covered by the same check." % (
                r.randrange(10, 99), i, r.randrange(1, 28), r.choice(MONTHS), r.randrange(0, 24), r.randrange(0, 60),
                sysn, place, VERBS_FAIL[k], who, r.choice(CAUSES), r.randrange(8, 190), r.randrange(40, 9000),
                r.choice(ADJ), r.choice(FIXES), r.randrange(12, 80), r.randrange(1, 4),
                r.choice(["queue depth", "certificate expiry", "disk usage", "retry count", "p95 latency"]),
                r.randrange(2, 7), r.choice(SYSTEMS)))


def g_minutes(r, i):
    a, b, c = person(r), person(r), person(r)
    return ("Meeting %d. Present: %s, %s and %s. %s opened with the budget line for %s, now %d thousand against a plan of %d thousand. "
            "%s was %s about the schedule and asked for the %s decision to be moved by %d days; %s agreed provided the %s review "
            "stays on its date. The group spent a while on %s and concluded that nothing should change before the next quarter. "
            "Action: %s to draft a one-page summary by %s; %s to check the figures with the team at %s." % (
                i, a, b, c, a, r.choice(PLACES), r.randrange(40, 900), r.randrange(40, 900), b, r.choice(ADJ),
                r.choice(CLAUSES), r.randrange(2, 21), c, r.choice(CLAUSES), r.choice(SYSTEMS), c,
                "%d %s" % (r.randrange(1, 28), r.choice(MONTHS)), a, r.choice(PLACES)))


def g_spec(r, i):
    p = r.choice(PRODUCTS)
    return ("Requirement R%d-%d. The %s service shall accept up to %d requests per second per tenant and shall answer within %d ms "
            "at the 95th percentile when %s is healthy. When %s is unavailable the service shall degrade by %s and shall record the "
            "event with a correlation id. Configuration lives under the key '%s.%s' and defaults to %d. Rationale: operators at "
            "%s reported that %s %s during peak hours, and the previous design had no defined limit. Verification: load test "
            "with %d tenants for %d minutes, then inspect the audit trail." % (
                r.randrange(1, 40), i, p, r.randrange(20, 4000), r.randrange(30, 900), r.choice(SYSTEMS), r.choice(SYSTEMS),
                r.choice(["serving cached data", "queueing writes", "rejecting new sessions", "dropping optional fields"]),
                p.lower(), r.choice(["limit", "window", "burst", "ttl"]), r.randrange(1, 500), r.choice(PLACES),
                r.choice(SYSTEMS), r.choice(VERBS_FAIL), r.randrange(3, 300), r.randrange(5, 90)))


def g_recipe(r, i):
    f1, f2, f3 = r.sample(FOODS, 3)
    return ("Recipe %d: %s with %s and %s. Serves %d. Start by choosing %s that feels %s to the touch, then %s the %s. "
            "Meanwhile %s the %s with a pinch of salt until it is %s. Combine at the end and rest for %d minutes before serving. "
            "Cook's note from %s: this version uses less %s than the one in the old family book and keeps well for %d days in a cold room. "
            "Wine or beer pairing: something %s." % (
                i, f1, f2, f3, r.randrange(2, 10), f1, r.choice(ADJ), r.choice(METHODS), f2, r.choice(METHODS), f3,
                r.choice(["tender", "glossy", "just short of dry", "deeply golden"]), r.randrange(3, 40), person(r),
                r.choice(FOODS), r.randrange(2, 9), r.choice(["crisp and low in alcohol", "round and slightly sweet",
                                                              "dark and bitter", "light, with a dry finish"])))


def g_abstract(r, i):
    f = r.choice(FIELDS)
    return ("Study %d (%s, %d). The authors followed %d sites over %d years to measure %s and reported %s. "
            "The sample was drawn from %s and %s, with %d percent of observations excluded for missing covariates. "
            "A pre-registered analysis found %s, but an exploratory re-analysis with a different baseline showed %s. "
            "The discussion warns against extrapolating beyond the observed range and proposes a follow-up with %d additional sites." % (
                i, f, r.randrange(1998, 2026), r.randrange(4, 90), r.randrange(2, 15), f, r.choice(FINDINGS),
                r.choice(PLACES), r.choice(PLACES), r.randrange(2, 31), r.choice(FINDINGS), r.choice(FINDINGS), r.randrange(3, 40)))


def g_contract(r, i):
    return ("Section %d.%d (%s). The Supplier shall comply with the %s requirements set out in Schedule %d. Where the Customer "
            "gives notice of a defect within %d days, the Supplier shall respond within %d working days and, if the defect is "
            "confirmed, correct it at its own cost. The parties acknowledge that %s at %s is the reference site for any dispute "
            "about measurement. Payment is due %d days after the invoice date, indexed to the reference rate published in %s. "
            "Nothing in this section limits liability for the matters listed in section %d." % (
                r.randrange(2, 19), i, r.choice(CLAUSES), r.choice(CLAUSES), r.randrange(1, 9), r.randrange(5, 60),
                r.randrange(1, 10), r.choice(SYSTEMS), r.choice(PLACES), r.randrange(14, 90), r.choice(MONTHS), r.randrange(2, 19)))


def g_diary(r, i):
    return ("Day %d. Woke in %s to a %s sky. Walked for about %d minutes before %s, who had been %s all morning, offered a lift to %s. "
            "Lunch was %s with %s, which the owner insisted was a local habit. In the afternoon I wrote postcards and lost an argument "
            "about the timetable with a %s conductor. The evening ended with %s on a bench, counting boats, and a note to self "
            "to stay one more night than planned." % (
                i, r.choice(PLACES), r.choice(["pewter", "pale gold", "bruised", "washed-out blue", "low grey"]), r.randrange(10, 120),
                person(r), r.choice(ADJ), r.choice(PLACES), r.choice(FOODS), r.choice(FOODS), r.choice(ADJ),
                r.choice(["tea", "a pint of something dark", "bread and cheese", "sunflower seeds"])))


def g_changelog(r, i):
    p = r.choice(PRODUCTS)
    return ("%s %d.%d.%d (%d %s). Fixed: a bug where %s %s, triggered by %s. Changed: the default for '%s.%s' is now %d (was %d); existing "
            "configurations keep their value. Added: a %s report and an environment variable to turn it off. Security: updated "
            "%s after a review by %s. Known issue: on %s the first start can take up to %d seconds longer than usual." % (
                p, r.randrange(1, 9), r.randrange(0, 30), r.randrange(0, 12), r.randrange(1, 28), r.choice(MONTHS), r.choice(SYSTEMS),
                r.choice(VERBS_FAIL), r.choice(CAUSES), p.lower(), r.choice(["timeout", "retries", "batch", "cache"]),
                r.randrange(2, 300), r.randrange(1, 100), r.choice(["daily", "weekly", "per-tenant", "diagnostic"]),
                r.choice(SYSTEMS), person(r), r.choice(PLACES), r.randrange(5, 60)))


def g_interview(r, i):
    a, b = person(r), person(r)
    return ("Interview %d. %s asked %s why the project at %s had changed course. %s answered that the original plan "
            "assumed %s, and that when the first results came in the team found %s. 'We were %s about it for a month,' %s said, "
            "'and then we simply measured again.' Asked what advice to give a newcomer, %s mentioned %s and said that %s "
            "had been the single most useful habit, more than any tool." % (
                i, a, b, r.choice(PLACES), b, r.choice(CAUSES), r.choice(FINDINGS), r.choice(ADJ), b, b,
                r.choice(FOODS) if i % 3 == 0 else r.choice(FIELDS), r.choice(["keeping a written log", "asking the dull question first",
                                                                              "pairing with someone sceptical", "shipping smaller changes"])))


def g_ticket(r, i):
    return ("Ticket SUP-%d. Reporter: %s at %s. Summary: %s %s since %d %s. Customer impact: %s. Troubleshooting so far: restarted %s, "
            "checked %s, compared with the working site at %s. Suspected cause: %s. Workaround: %s. Priority was set to %s after "
            "%d similar reports in %d days." % (
                r.randrange(1000, 9999), person(r), r.choice(PLACES), sentence_case(r.choice(SYSTEMS)), r.choice(VERBS_FAIL),
                r.randrange(1, 28), r.choice(MONTHS), r.choice(["two shifts blocked", "invoices delayed", "no customer visible effect",
                                                              "a partner threatened to escalate"]),
                r.choice(SYSTEMS), r.choice(SYSTEMS), r.choice(PLACES), r.choice(CAUSES), r.choice(FIXES),
                r.choice(["low", "normal", "high", "urgent"]), r.randrange(2, 30), r.randrange(2, 20)))


GENRES = [
    ("an incident log", g_incident, ["What was the most common cause listed across the incidents, and name two incidents that involved {sys}?",
                                  "List every incident where more than 5000 users saw errors, with its number and the system affected.",
                                  "Summarise the pattern in the follow-up actions, and say which monitoring gap recurs most.",
                                  "Which incident had the longest user-visible duration, and what fixed it?"]),
    ("a set of meeting minutes", g_minutes, ["Who was asked to draft summaries most often, and by when in the earliest meeting?",
                                    "Which clause or decision was most often asked to be moved, and how many days were requested in the first and last mention?",
                                    "Write a five-line digest of the action items across all meetings.",
                                    "Which meeting had the largest gap between the current budget figure and the plan, and what was it?"]),
    ("a requirements document", g_spec, ["Which requirement has the highest per-tenant request limit, and how does the service degrade in that case?",
                                       "Summarise the verification approach used across the requirements.",
                                       "List the configuration keys that appear and say which have the smallest defaults.",
                                       "Identify two requirements whose rationale refers to the same operating site and describe the shared concern."]),
    ("a cookbook extract", g_recipe, ["Which recipe serves the most people, and what are its main ingredients?",
                                    "Which ingredient shows up most often, and in which recipes?",
                                    "Create a menu of three courses using only recipes from this text, and explain the ordering.",
                                    "Which cook's notes mention keeping time in days, and what are the longest and shortest?"]),
    ("a collection of research abstracts", g_abstract, ["Which study followed the most sites, and how long did it run?",
                                        "Group the studies by whether the exploratory re-analysis contradicted the pre-registered one, and give two examples.",
                                        "Summarise the recurring caveats the authors raise.",
                                        "List the fields studied and which one has the earliest publication year."]),
    ("a contract extract", g_contract, ["Which sections refer to a notice period, and what are the shortest and longest?",
                                      "What are the payment terms in the first and last sections?",
                                      "Summarise what is said about the reference site for disputes.",
                                      "Which sections limit liability or point to another section, and which ones do they point to?"]),
    ("a travel diary", g_diary, ["Where did the traveller stay on the first and last days?",
                               "Who offered lifts, and who was described as restless?",
                               "Summarise the traveller's mood across the diary in one paragraph.",
                               "Which meals are mentioned and how often do the same foods recur?"]),
    ("a set of release notes", g_changelog, ["Which product versions changed a default, and what were the old and new values in the first and last such note?",
                                    "Summarise the security items and who reviewed them.",
                                    "List all known issues mentioning start times and the longest delay.",
                                    "Which products appear and how many releases does each have?"]),
    ("a set of interview transcripts", g_interview, ["Which projects are mentioned and what reasons did interviewees give for the change of course?",
                                            "What advice do interviewees give newcomers? List by interview number.",
                                            "Who was interviewed most often and what did they emphasise?",
                                            "Summarise the shared lessons in five bullet points."]),
    ("a support ticket log", g_ticket, ["How many tickets had priority urgent, and which sites reported them?",
                                      "Which suspected causes occur more than once?",
                                      "Summarise the workarounds recommended and group them by type.",
                                      "Which ticket describes customer impact of delayed invoices, and what was done?"]),
]


def make_long(idx, r_master):
    """Document idx (0..39): genre idx % 10, variant idx // 10 picks the question and the seed."""
    gname, gen, questions = GENRES[idx % len(GENRES)]
    variant = idx // len(GENRES)
    r = random.Random(20261128 * 1000 + idx)
    entries = []
    words = 0
    i = 1
    target = 1500 + 120 * variant + r.randrange(0, 150)
    while words < target:
        e = gen(r, i)
        entries.append(e)
        words += len(e.split())
        i += 1
    doc = "\n\n".join(entries)
    q = questions[variant % len(questions)].format(sys=r.choice(SYSTEMS))
    intro = ["Below is %s. Read it carefully and answer the question at the end using only the text." % gname,
             "I am pasting %s. Please answer the question after it, quoting entry numbers where you can." % gname,
             "The following text, %s, was supplied by a colleague; I need a precise answer based only on it." % gname,
             "Here is %s (all names are fictional). Answer concisely and say if the text does not contain the answer." % gname][variant % 4]
    return "%s\n\n%s\n\nQuestion: %s" % (intro, doc, q), words


# ----------------------------------------------------------------------------------------------- assemble


def build():
    out = []
    for n, text in enumerate(CHAT):
        msgs = []
        if n in CHAT_SYSTEM:
            msgs.append({"role": "system", "content": CHAT_SYSTEM[n]})
        msgs.append({"role": "user", "content": text})
        if n in CHAT_FOLLOWUP:
            msgs.append({"role": "assistant", "content": "Understood. Here is a first answer; tell me if you want more detail on any point."})
            msgs.append({"role": "user", "content": CHAT_FOLLOWUP[n]})
        out.append({"id": "c-%03d" % (n + 1), "class": "chat", "messages": msgs})
    for n, text in enumerate(CODE):
        out.append({"id": "k-%03d" % (n + 1), "class": "code", "messages": [{"role": "user", "content": text}]})
    for n, (user, tools, prior) in enumerate(TOOLS_CASES):
        msgs = []
        if n in TOOL_SYSTEM:
            msgs.append({"role": "system", "content": TOOL_SYSTEM[n]})
        if prior is None:
            msgs.append({"role": "user", "content": user})
        else:
            name, args, result = prior
            cid = "call_%03d" % (n + 1)
            msgs.append({"role": "user", "content": "Please look that up for me."})
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
            msgs.append({"role": "assistant", "content": "Here is what I found: " + result})
            msgs.append({"role": "user", "content": user})
        out.append({"id": "t-%03d" % (n + 1), "class": "tool", "messages": msgs, "tools": tools})
    rm = random.Random(1)
    for n in range(40):
        text, _ = make_long(n, rm)
        out.append({"id": "l-%03d" % (n + 1), "class": "long", "messages": [{"role": "user", "content": text}]})
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "scrape_prompts.jsonl")
    rows = build()
    counts = {}
    for row in rows:
        counts[row["class"]] = counts.get(row["class"], 0) + 1
    assert counts == {"chat": 60, "code": 60, "tool": 40, "long": 40}, counts
    assert len(CHAT) == 60 and len(CODE) == 60 and len(TOOLS_CASES) == 40
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")
    print("wrote %d prompts to %s: %s" % (len(rows), path, counts))


if __name__ == "__main__":
    main()
