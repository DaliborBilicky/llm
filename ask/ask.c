#define _DEFAULT_SOURCE
#include <curl/curl.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PORT 9931
#define STRIFY_(x) #x
#define STRIFY(x) STRIFY_(x)
#define BASE_URL "http://127.0.0.1:" STRIFY(PORT)
#define URL_HEALTH BASE_URL "/health"
#define URL_CHAT BASE_URL "/v1/chat/completions"

#define PATH_STATE "llm/ask/server.run"
#define PATH_SP "llm/ask/prompt.sys"
#define PATH_LOG "llm/ask/server.log"
#define PATH_BIN "llm/llama/build/bin/llama-server"

#define STR_LIT(s, lit) str_append((s), (lit), sizeof(lit) - 1)

#define C_RESET "\033[0m"
#define C_BOLD "\033[1m"
#define C_DIM "\033[2m"
#define C_RED "\033[31m"
#define C_GREEN "\033[32m"
#define C_YELLOW "\033[33m"
#define C_CYAN "\033[36m"

typedef struct {
  const char *alias;
  const char *name;
  const char *file;
  int ctx;
  double temp;
} ModelInfo;

static const ModelInfo MODELS[] = {
    {"q2", "Qwen3.5-2B", "Qwen3.5-2B-Q4_K_M.gguf", 32768, 0.6},
    {"q4", "Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf", 16384, 0.6},
    {"q9", "Qwen3.5-9B", "Qwen3.5-9B-Q4_K_M.gguf", 8192, 0.5},
    {"m9", "MiMo-V2.6-Distill-Qwen-9B", "MiMo-V2.6-Distill-Qwen-9B-Q4_K_M.gguf",
     8192, 0.4},
};
#define NUM_MODELS ((int)(sizeof(MODELS) / sizeof(MODELS[0])))

static volatile sig_atomic_t g_interrupted = 0;
static volatile sig_atomic_t g_skip_think = 0;
static volatile sig_atomic_t g_in_think = 0;

static bool g_tty_err = false;
static bool g_color_err = false;
static bool g_color_out = false;
static bool g_status_open = false;

static bool env_allows_color(void) {
  const char *nc = getenv("NO_COLOR");
  if (nc && nc[0] != '\0')
    return false;
  const char *term = getenv("TERM");
  if (term && strcmp(term, "dumb") == 0)
    return false;
  return true;
}

static inline const char *ce(const char *code) {
  return g_color_err ? code : "";
}
static inline const char *co(const char *code) {
  return g_color_out ? code : "";
}

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void on_sigint(int sig) {
  (void)sig;
  if (g_in_think && !g_skip_think)
    g_skip_think = 1;
  else
    g_interrupted = 1;
}

static void vstatus(bool keep_open, const char *glyph, const char *color,
                    const char *fmt, va_list ap) {
  if (g_tty_err && g_status_open)
    fputs("\r\033[K", stderr);
  if (glyph && glyph[0])
    fprintf(stderr, "%s%s%s ", ce(color), glyph, ce(C_RESET));
  vfprintf(stderr, fmt, ap);
  if (g_tty_err && keep_open) {
    fflush(stderr);
    g_status_open = true;
  } else {
    fputc('\n', stderr);
    g_status_open = false;
  }
}

static void status_info(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vstatus(false, "·", C_CYAN, fmt, ap);
  va_end(ap);
}

static void status_ok(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vstatus(false, "✓", C_GREEN, fmt, ap);
  va_end(ap);
}

static void status_warn(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vstatus(false, "!", C_YELLOW, fmt, ap);
  va_end(ap);
}

static void status_err(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vstatus(false, "✗", C_RED, fmt, ap);
  va_end(ap);
}

static void status_wait(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vstatus(true, "○", C_CYAN, fmt, ap);
  va_end(ap);
}

static const ModelInfo *find_model(const char *alias) {
  if (alias) {
    for (int i = 0; i < NUM_MODELS; i++) {
      if (strcmp(MODELS[i].alias, alias) == 0)
        return &MODELS[i];
    }
  }
  return &MODELS[0];
}

typedef struct {
  char *buf;
  size_t len, cap;
} Str;

static void str_init(Str *s) {
  s->cap = 1024;
  s->len = 0;
  s->buf = malloc(s->cap);
  if (!s->buf) {
    perror("malloc");
    exit(1);
  }
  s->buf[0] = '\0';
}

static void str_clear(Str *s) {
  s->len = 0;
  s->buf[0] = '\0';
}

static void str_append(Str *s, const char *data, size_t n) {
  if (s->len + n + 1 > s->cap) {
    while (s->len + n + 1 > s->cap)
      s->cap *= 2;
    s->buf = realloc(s->buf, s->cap);
    if (!s->buf) {
      perror("realloc");
      exit(1);
    }
  }
  memcpy(s->buf + s->len, data, n);
  s->len += n;
  s->buf[s->len] = '\0';
}

static void json_escape(Str *out, const char *in) {
  for (; *in; in++) {
    switch (*in) {
    case '"':
      STR_LIT(out, "\\\"");
      break;
    case '\\':
      STR_LIT(out, "\\\\");
      break;
    case '\b':
      STR_LIT(out, "\\b");
      break;
    case '\f':
      STR_LIT(out, "\\f");
      break;
    case '\n':
      STR_LIT(out, "\\n");
      break;
    case '\r':
      STR_LIT(out, "\\r");
      break;
    case '\t':
      STR_LIT(out, "\\t");
      break;
    default:
      str_append(out, in, 1);
      break;
    }
  }
}

static void clean_stdin(Str *dst, const char *src) {
  int blank_run = 0;
  for (const char *p = src; *p;) {
    const char *eol = strchr(p, '\n');
    size_t len = eol ? (size_t)(eol - p) : strlen(p);
    while (len > 0 &&
           (p[len - 1] == ' ' || p[len - 1] == '\t' || p[len - 1] == '\r'))
      len--;

    if (len == 0) {
      if (++blank_run == 1 && dst->len > 0)
        str_append(dst, "\n", 1);
    } else {
      blank_run = 0;
      str_append(dst, p, len);
      if (eol)
        str_append(dst, "\n", 1);
    }
    if (!eol)
      break;
    p = eol + 1;
  }
}

static void make_path(char *dst, size_t sz, const char *rel) {
  const char *home = getenv("HOME");
  snprintf(dst, sz, "%s/%s", home ? home : "/tmp", rel);
}

static bool read_state(pid_t *pid_out, char *model_out, int *ctx_out,
                       double *temp_out) {
  char path[512];
  make_path(path, sizeof(path), PATH_STATE);
  FILE *f = fopen(path, "r");
  if (!f)
    return false;
  int pid = 0, ctx = 0;
  double temp = -1.0;
  model_out[0] = '\0';
  int ok = fscanf(f, "%d %31s %d %lf", &pid, model_out, &ctx, &temp);
  fclose(f);
  if (ok >= 2 && pid > 0) {
    const ModelInfo *m = find_model(model_out);
    *pid_out = (pid_t)pid;
    *ctx_out = (ok >= 3 && ctx > 0) ? ctx : m->ctx;
    *temp_out = (ok >= 4 && temp >= 0.0) ? temp : m->temp;
    return true;
  }
  return false;
}

static void write_state(pid_t pid, const char *alias, int ctx, double temp) {
  char path[512];
  make_path(path, sizeof(path), PATH_STATE);
  FILE *f = fopen(path, "w");
  if (f) {
    fprintf(f, "%d %s %d %.2f\n", (int)pid, alias, ctx, temp);
    fclose(f);
  }
}

static void clear_state(void) {
  char path[512];
  make_path(path, sizeof(path), PATH_STATE);
  remove(path);
}

static void save_sp(const char *sp) {
  char path[512];
  make_path(path, sizeof(path), PATH_SP);
  if (!sp || !sp[0]) {
    remove(path);
    return;
  }
  FILE *f = fopen(path, "w");
  if (f) {
    fputs(sp, f);
    fclose(f);
  }
}

static char *load_sp(void) {
  char path[512];
  make_path(path, sizeof(path), PATH_SP);
  FILE *f = fopen(path, "r");
  if (!f)
    return NULL;
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  if (sz <= 0) {
    fclose(f);
    return NULL;
  }
  rewind(f);
  char *buf = malloc((size_t)sz + 1);
  if (!buf) {
    fclose(f);
    return NULL;
  }
  buf[fread(buf, 1, (size_t)sz, f)] = '\0';
  fclose(f);
  return buf;
}

static bool server_alive(pid_t pid) { return pid > 0 && kill(pid, 0) == 0; }

static size_t discard_cb(void *ptr, size_t size, size_t nmemb, void *ud) {
  (void)ptr;
  (void)ud;
  return size * nmemb;
}

static bool health_ok(CURL *c) {
  curl_easy_setopt(c, CURLOPT_URL, URL_HEALTH);
  curl_easy_setopt(c, CURLOPT_TIMEOUT, 2L);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, discard_cb);
  CURLcode res = curl_easy_perform(c);
  long code = 0;
  if (res == CURLE_OK)
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
  return res == CURLE_OK && code == 200;
}

static void stop_server(bool verbose) {
  pid_t pid = 0;
  char cur[32] = {0};
  int cur_ctx = 0;
  double cur_temp = 0.0;
  if (!read_state(&pid, cur, &cur_ctx, &cur_temp) || !server_alive(pid)) {
    clear_state();
    if (verbose)
      status_info("Server is not running");
    return;
  }
  const char *name = find_model(cur)->name;
  if (verbose)
    status_wait("Stopping %s%s%s...", ce(C_BOLD), name, ce(C_RESET));
  kill(pid, SIGTERM);
  for (int i = 0; i < 30 && server_alive(pid); i++)
    usleep(100000);
  if (server_alive(pid))
    kill(pid, SIGKILL);
  clear_state();
  if (verbose)
    status_ok("Stopped %s%s%s", ce(C_BOLD), name, ce(C_RESET));
}

static bool start_server(const ModelInfo *m, int ctx, double temp) {
  char bin[512], rel_model[256], model_path[512], log_path[512], ctx_s[16];
  make_path(bin, sizeof(bin), PATH_BIN);
  snprintf(rel_model, sizeof(rel_model), "llm/models/%s", m->file);
  make_path(model_path, sizeof(model_path), rel_model);
  make_path(log_path, sizeof(log_path), PATH_LOG);
  snprintf(ctx_s, sizeof(ctx_s), "%d", ctx);

  if (access(model_path, R_OK) != 0) {
    status_err("Missing model file: %s", m->file);
    if (strcmp(m->alias, MODELS[0].alias) != 0) {
      status_warn("Falling back to %s%s%s", ce(C_BOLD), MODELS[0].name,
                  ce(C_RESET));
      return start_server(&MODELS[0], MODELS[0].ctx, MODELS[0].temp);
    }
    return false;
  }

  double t0 = now_sec();
  status_wait("Starting %s%s%s %s(ctx %d · temp %.1f)%s...", ce(C_BOLD),
              m->name, ce(C_RESET), ce(C_DIM), ctx, temp, ce(C_RESET));

  pid_t pid = fork();
  if (pid < 0) {
    perror("fork");
    return false;
  }
  if (pid == 0) {
    setsid();
    int fd = open(log_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
      dup2(fd, STDOUT_FILENO);
      dup2(fd, STDERR_FILENO);
      close(fd);
    }
    int devnull = open("/dev/null", O_RDONLY);
    if (devnull >= 0) {
      dup2(devnull, STDIN_FILENO);
      close(devnull);
    }
    execl(bin, bin, "-m", model_path, "-c", ctx_s, "-np", "1", "-ngl", "99",
          "-fa", "on", "--top-k", "20", "--top-p", "0.95", "--min-p", "0.0",
          "--port", STRIFY(PORT), (char *)NULL);
    _exit(127);
  }

  write_state(pid, m->alias, ctx, temp);

  CURL *c = curl_easy_init();
  bool ok = false;
  for (int i = 0; i < 60 && c; i++) {
    if (!server_alive(pid)) {
      status_err("Failed to start %s(%s)%s", ce(C_DIM), log_path, ce(C_RESET));
      clear_state();
      break;
    }
    if (health_ok(c)) {
      status_ok("%s%s%s ready %s(%.1fs · ctx %d · temp %.1f)%s", ce(C_BOLD),
                m->name, ce(C_RESET), ce(C_DIM), now_sec() - t0, ctx, temp,
                ce(C_RESET));
      ok = true;
      break;
    }
    usleep(500000);
  }
  if (c)
    curl_easy_cleanup(c);
  if (!ok && server_alive(pid))
    status_err("Start timed out %s(%s)%s", ce(C_DIM), log_path, ce(C_RESET));
  return ok;
}

typedef struct {
  Str line_buf;
  Str think_buf;
  int think_count;
  int think_budget;
  int prompt_tokens;
  int completion_tokens;
  int total_tokens;
  double think_start;
  bool in_think;
  bool think_bol;
  bool budget_hit;
} StreamState;

static inline bool should_abort(const StreamState *st) {
  return g_interrupted || (g_skip_think && g_in_think) ||
         (st && st->budget_hit);
}

static bool emit_json_str(const char *p, FILE *out, Str *cap, StreamState *st,
                          bool gutter) {
  if (*p == '"')
    return false;
  while (*p && *p != '"') {
    char ch = *p;
    if (*p == '\\' && p[1]) {
      p++;
      switch (*p) {
      case 'n':
        ch = '\n';
        break;
      case 'r':
        ch = '\r';
        break;
      case 't':
        ch = '\t';
        break;
      case '"':
        ch = '"';
        break;
      case '\\':
        ch = '\\';
        break;
      case '/':
        ch = '/';
        break;
      default:
        ch = *p;
        break;
      }
    }
    if (out) {
      if (gutter && st) {
        if (st->think_bol) {
          fprintf(out, "%s│%s %s", ce(C_CYAN), ce(C_RESET), ce(C_DIM));
          st->think_bol = false;
        }
        fputc(ch, out);
        if (ch == '\n') {
          fputs(ce(C_RESET), out);
          st->think_bol = true;
        }
      } else {
        fputc(ch, out);
      }
    }
    if (cap)
      str_append(cap, &ch, 1);
    p++;
  }
  if (out)
    fflush(out);
  return true;
}

static void open_think(StreamState *st) {
  if (st->in_think)
    return;
  st->in_think = true;
  st->think_bol = true;
  st->think_start = now_sec();
  g_in_think = 1;
  if (g_tty_err) {
    fprintf(stderr, "%s╭─ Reasoning%s %s(Ctrl+C to skip)%s\n", ce(C_CYAN),
            ce(C_RESET), ce(C_DIM), ce(C_RESET));
    fflush(stderr);
  }
}

static void close_think(StreamState *st, const char *note) {
  if (!st->in_think)
    return;
  if (g_tty_err) {
    double dt = now_sec() - st->think_start;
    if (!st->think_bol)
      fprintf(stderr, "%s\n", ce(C_RESET));
    fprintf(stderr, "%s╰─%s %s%s · %d tokens · %.1fs%s\n\n", ce(C_CYAN),
            ce(C_RESET), ce(C_DIM), note ? note : "Done", st->think_count, dt,
            ce(C_RESET));
    fflush(stderr);
  }
  st->in_think = false;
  st->think_bol = false;
  g_in_think = 0;
}

static int parse_json_int(const char *s, const char *key) {
  const char *p = strstr(s, key);
  if (!p)
    return -1;
  p += strlen(key);
  while (*p == ' ' || *p == '\t')
    p++;
  return (*p >= '0' && *p <= '9') ? atoi(p) : -1;
}

static void handle_line(StreamState *st, const char *line) {
  if (strncmp(line, "data: {", 7) != 0)
    return;
  const char *json = line + 6;
  const char *p;

  if ((p = strstr(json, "\"reasoning_content\":\""))) {
    open_think(st);
    if (emit_json_str(p + 21, g_tty_err ? stderr : NULL, &st->think_buf, st,
                      true)) {
      st->think_count++;
      if (st->think_budget > 0 && st->think_count > st->think_budget + 16)
        st->budget_hit = true;
    }
  } else if ((p = strstr(json, "\"content\":\""))) {
    close_think(st, NULL);
    emit_json_str(p + 11, stdout, NULL, NULL, false);
  }

  const char *u = strstr(json, "\"usage\":");
  if (u) {
    int pt = parse_json_int(u, "\"prompt_tokens\":");
    int ct = parse_json_int(u, "\"completion_tokens\":");
    int tt = parse_json_int(u, "\"total_tokens\":");
    if (pt >= 0)
      st->prompt_tokens += pt;
    if (ct >= 0)
      st->completion_tokens += ct;
    if (tt >= 0)
      st->total_tokens += tt;
  }
}

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *ud) {
  StreamState *st = (StreamState *)ud;
  if (should_abort(st))
    return 0;
  size_t total = size * nmemb;
  const char *data = (const char *)ptr;
  for (size_t i = 0; i < total; i++) {
    if (data[i] == '\n') {
      handle_line(st, st->line_buf.buf);
      str_clear(&st->line_buf);
      if (should_abort(st))
        return 0;
    } else {
      str_append(&st->line_buf, &data[i], 1);
    }
  }
  return total;
}

static int xfer_cb(void *clientp, curl_off_t dlt, curl_off_t dln,
                   curl_off_t ult, curl_off_t uln) {
  (void)dlt;
  (void)dln;
  (void)ult;
  (void)uln;
  return should_abort((const StreamState *)clientp) ? 1 : 0;
}

static CURLcode run_chat_request(const char *body_json, StreamState *st) {
  CURL *curl = curl_easy_init();
  if (!curl)
    return CURLE_FAILED_INIT;

  struct curl_slist *hdrs =
      curl_slist_append(NULL, "Content-Type: application/json");
  curl_easy_setopt(curl, CURLOPT_URL, URL_CHAT);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body_json);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, st);
  curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, xfer_cb);
  curl_easy_setopt(curl, CURLOPT_XFERINFODATA, st);

  CURLcode res = curl_easy_perform(curl);
  curl_slist_free_all(hdrs);
  curl_easy_cleanup(curl);
  return res;
}

static void build_body(Str *body, const char *sys_prompt, const char *user_msg,
                       const char *partial_think, double temp, bool think,
                       int think_budget) {
  str_clear(body);
  STR_LIT(body, "{\"messages\":[");
  if (sys_prompt && sys_prompt[0]) {
    STR_LIT(body, "{\"role\":\"system\",\"content\":\"");
    json_escape(body, sys_prompt);
    STR_LIT(body, "\"},");
  }
  STR_LIT(body, "{\"role\":\"user\",\"content\":\"");
  json_escape(body, user_msg);
  STR_LIT(body, "\"}");

  if (partial_think && partial_think[0]) {
    STR_LIT(body, ",{\"role\":\"assistant\",\"content\":\"<think>\\n");
    json_escape(body, partial_think);
    STR_LIT(body, "\\n</think>\"},{\"role\":\"user\",\"content\":\"Stop "
                  "thinking and give your final answer now.\"}");
  }

  char tbuf[256];
  snprintf(tbuf, sizeof(tbuf),
           "],\"temperature\":%.2f,\"stream\":true,"
           "\"stream_options\":{\"include_usage\":true},"
           "\"chat_template_kwargs\":{\"enable_thinking\":%s}",
           temp, think ? "true" : "false");
  str_append(body, tbuf, strlen(tbuf));

  if (!partial_think && think_budget >= 0) {
    snprintf(tbuf, sizeof(tbuf), ",\"reasoning_budget_tokens\":%d",
             think_budget);
    str_append(body, tbuf, strlen(tbuf));
  }
  STR_LIT(body, "}");
}

static void print_help(void) {
  printf("%sask%s %s— local llama.cpp CLI%s\n\n", co(C_BOLD), co(C_RESET),
         co(C_DIM), co(C_RESET));

  printf("%sUSAGE%s\n", co(C_BOLD), co(C_RESET));
  printf("  ask [options] <prompt>\n"
         "  <cmd> | ask [options] [prompt]\n\n");

  printf("%sOPTIONS%s\n", co(C_BOLD), co(C_RESET));
  printf("  %s-m <alias>%s     Select model (default: %s)\n", co(C_CYAN),
         co(C_RESET), MODELS[0].alias);
  printf("  %s-c <tokens>%s    Context size at server start\n", co(C_CYAN),
         co(C_RESET));
  printf("  %s-t <temp>%s      Temperature at server start (0.0–2.0)\n",
         co(C_CYAN), co(C_RESET));
  printf("  %s-r [tokens]%s    Enable reasoning (0 disables, Ctrl+C skips)\n",
         co(C_CYAN), co(C_RESET));
  printf("  %s-sp <text>%s     Save persistent system prompt (\"\" clears)\n",
         co(C_CYAN), co(C_RESET));
  printf("  %s-q%s             Stop running server\n", co(C_CYAN), co(C_RESET));
  printf("  %s-h, --help%s     Show this help message\n\n", co(C_CYAN),
         co(C_RESET));

  printf("%sMODELS%s\n", co(C_BOLD), co(C_RESET));
  for (int i = 0; i < NUM_MODELS; i++) {
    printf("  %s%-4s%s %-26s %sctx %-5d  temp %.1f%s%s\n", co(C_CYAN),
           MODELS[i].alias, co(C_RESET), MODELS[i].name, co(C_DIM),
           MODELS[i].ctx, MODELS[i].temp, i == 0 ? "  (default)" : "",
           co(C_RESET));
  }

  printf("\n%sEXAMPLES%s\n", co(C_BOLD), co(C_RESET));
  printf("  %sask \"Explain fork() vs exec()\"%s\n", co(C_DIM), co(C_RESET));
  printf("  %sask -m q9 -c 16384 -t 0.3 -r 512 \"Review this algorithm\"%s\n",
         co(C_DIM), co(C_RESET));
  printf("  %sgit diff | ask \"Write a concise commit message\"%s\n", co(C_DIM),
         co(C_RESET));
}

int main(int argc, char **argv) {
  const char *req_model = NULL;
  const char *sys_prompt = NULL;
  char *saved_sp = NULL;
  bool sp_set = false, think = false, do_quit = false;
  bool ctx_set = false, temp_set = false;
  int think_budget = 0;
  int req_ctx = -1;
  double req_temp = -1.0;
  int rc = 0;
  bool curl_ready = false;

  Str msg, body;
  StreamState st = {0};
  str_init(&msg);
  str_init(&body);
  str_init(&st.line_buf);
  str_init(&st.think_buf);

  g_tty_err = isatty(STDERR_FILENO);
  bool allow_color = env_allows_color();
  g_color_err = g_tty_err && allow_color;
  g_color_out = isatty(STDOUT_FILENO) && allow_color;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      print_help();
      goto cleanup;
    } else if (strcmp(argv[i], "-q") == 0) {
      do_quit = true;
    } else if (strcmp(argv[i], "-r") == 0) {
      think = true;
      if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') {
        think_budget = atoi(argv[++i]);
        if (think_budget == 0)
          think = false;
      } else {
        think_budget = -1;
      }
    } else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
      req_model = argv[++i];
    } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
      req_ctx = atoi(argv[++i]);
      if (req_ctx <= 0) {
        status_err("Invalid context size: %s", argv[i]);
        rc = 1;
        goto cleanup;
      }
      ctx_set = true;
    } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
      char *end = NULL;
      req_temp = strtod(argv[++i], &end);
      if (end == argv[i] || *end != '\0' || req_temp < 0.0 || req_temp > 2.0) {
        status_err("Invalid temperature: %s (expected 0.0–2.0)", argv[i]);
        rc = 1;
        goto cleanup;
      }
      temp_set = true;
    } else if (strcmp(argv[i], "-sp") == 0 && i + 1 < argc) {
      sys_prompt = argv[++i];
      sp_set = true;
    } else {
      if (msg.len > 0)
        STR_LIT(&msg, " ");
      str_append(&msg, argv[i], strlen(argv[i]));
    }
  }

  if (do_quit) {
    stop_server(true);
    goto cleanup;
  }

  if (sp_set) {
    save_sp(sys_prompt);
    status_ok((sys_prompt && sys_prompt[0]) ? "System prompt saved"
                                            : "System prompt cleared");
    if (msg.len == 0 && isatty(STDIN_FILENO))
      goto cleanup;
  } else {
    saved_sp = load_sp();
    sys_prompt = saved_sp;
  }

  if (!isatty(STDIN_FILENO)) {
    Str raw_in;
    str_init(&raw_in);
    char tmp[4096];
    size_t n;
    while ((n = fread(tmp, 1, sizeof(tmp), stdin)) > 0)
      str_append(&raw_in, tmp, n);
    if (raw_in.len > 0) {
      if (msg.len > 0)
        STR_LIT(&msg, "\n\n");
      clean_stdin(&msg, raw_in.buf);
    }
    free(raw_in.buf);
  }

  if (msg.len == 0) {
    print_help();
    rc = 1;
    goto cleanup;
  }

  struct sigaction sa = {0};
  sa.sa_handler = on_sigint;
  sigaction(SIGINT, &sa, NULL);

  curl_global_init(CURL_GLOBAL_DEFAULT);
  curl_ready = true;

  pid_t pid = 0;
  char running_alias[32] = {0};
  int running_ctx = 0;
  double running_temp = 0.0;
  bool is_running =
      read_state(&pid, running_alias, &running_ctx, &running_temp) &&
      server_alive(pid);

  const ModelInfo *target;
  if (req_model) {
    target = find_model(req_model);
    if (is_running && strcmp(running_alias, target->alias) != 0) {
      stop_server(true);
      is_running = false;
    }
  } else {
    target = is_running ? find_model(running_alias) : &MODELS[0];
  }

  int active_ctx;
  double active_temp;

  if (!is_running) {
    active_ctx = ctx_set ? req_ctx : target->ctx;
    active_temp = temp_set ? req_temp : target->temp;
    if (!start_server(target, active_ctx, active_temp)) {
      rc = 1;
      goto cleanup;
    }
  } else {
    double dt = req_temp - running_temp;
    if ((ctx_set && req_ctx != running_ctx) ||
        (temp_set && (dt < -0.001 || dt > 0.001))) {
      status_err("Cannot change -c or -t while server is running "
                 "(ctx %d · temp %.1f); run 'ask -q' first",
                 running_ctx, running_temp);
      rc = 1;
      goto cleanup;
    }
    active_ctx = running_ctx;
    active_temp = running_temp;
    status_info("%s%s%s %s(ctx %d · temp %.1f%s)%s", ce(C_BOLD), target->name,
                ce(C_RESET), ce(C_DIM), active_ctx, active_temp,
                think ? " · reasoning" : "", ce(C_RESET));
  }

  double req_t0 = now_sec();
  st.think_budget = think_budget;
  build_body(&body, sys_prompt, msg.buf, NULL, active_temp, think,
             think_budget);
  CURLcode res = run_chat_request(body.buf, &st);

  if (g_skip_think && !g_interrupted) {
    close_think(&st, "Skipped");
    g_skip_think = 0;
    str_clear(&st.line_buf);
    st.budget_hit = false;

    build_body(&body, sys_prompt, msg.buf, st.think_buf.buf, active_temp, false,
               -1);
    res = run_chat_request(body.buf, &st);
    putchar('\n');
    fflush(stdout);
  } else {
    const char *note = g_interrupted   ? "Stopped"
                       : st.budget_hit ? "Limit reached"
                                       : "Done";
    close_think(&st, note);
    putchar('\n');
    fflush(stdout);
  }

  if (g_interrupted) {
    status_warn("Interrupted");
    rc = 130;
  } else if (st.budget_hit) {
    status_err("Reasoning limit reached (%d tokens)", think_budget);
    rc = 1;
  } else if (res != CURLE_OK) {
    status_err("%s", curl_easy_strerror(res));
    rc = 1;
  } else if (g_tty_err) {
    double elapsed = now_sec() - req_t0;
    if (st.total_tokens > 0) {
      fprintf(stderr, "%s  %.1fs · %d in · %d out%s\n", ce(C_DIM), elapsed,
              st.prompt_tokens, st.completion_tokens, ce(C_RESET));
    } else {
      fprintf(stderr, "%s  %.1fs%s\n", ce(C_DIM), elapsed, ce(C_RESET));
    }
  }

cleanup:
  if (curl_ready)
    curl_global_cleanup();
  free(st.think_buf.buf);
  free(st.line_buf.buf);
  free(body.buf);
  free(saved_sp);
  free(msg.buf);
  return rc;
}
