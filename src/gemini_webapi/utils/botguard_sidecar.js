/* BotGuard sidecar for Gemini Web.
 *
 * Runs the BotGuard interpreter in a real Chrome page via playwright-core.
 * The WAA API key, request key and challenge are captured from the page's own
 * WAA/Create traffic, so no Google build constants are hardcoded here. Each
 * sidecar process owns one browser context and one user's cookies.
 *
 * Communication is JSON-lines over stdin/stdout:
 *   -> {"method": "init", "cookie": "...", "cookieEntries": [...], "proxy": "...",
 *       "url": "...", "locale": "...", "timezone": "...", "userAgent": "..."}
 *   -> {"id": 1, "method": "snapshot", "queryText": "...", ...}
 *   <- {"ready": true, "cookies": [...]}
 *   <- {"id": 1, "response": "!...", "salt": "...", "cookies": [...]}
 *
 * The Gemini page is only online during bootstrap. After the BotGuard VM is
 * ready, its Google cookies are exported once to Python and the browser context
 * network is frozen so background page activity cannot mutate the cookie jar.
 */
const fs = require("fs");
const crypto = require("crypto");
const readline = require("readline");

let chromium;
try {
  ({ chromium } = require("playwright-core"));
} catch (error) {
  process.stdout.write(
    JSON.stringify({
      ready: false,
      error:
        "playwright-core is not installed. Run: npm install playwright-core",
    }) + "\n",
  );
  process.exit(1);
}

const HEADLESS_ENV = (
  process.env.GEMINI_BOTGUARD_HEADLESS || "auto"
).toLowerCase();
const WAA_CREATE_PATH = "/google.internal.waa.v1.Waa/Create";
const CHALLENGE_TIMEOUT_MS = 30000;
const ROTATE_COOKIES_RE = /^https:\/\/accounts\.google\.com\/RotateCookies/i;
let activeBrowser = null;
let networkFrozen = false;

function parseProxy(raw) {
  if (!raw) return null;
  try {
    const url = new URL(raw);
    const proxy = { server: `${url.protocol}//${url.host}` };
    if (url.username) proxy.username = decodeURIComponent(url.username);
    if (url.password) proxy.password = decodeURIComponent(url.password);
    return proxy;
  } catch (error) {
    return { server: raw };
  }
}

function platformChromeCandidates() {
  if (process.platform === "win32") {
    return [
      "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
      "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
      process.env.LOCALAPPDATA &&
        `${process.env.LOCALAPPDATA}\\Google\\Chrome\\Application\\chrome.exe`,
    ];
  }
  if (process.platform === "darwin") {
    return ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"];
  }
  if (process.platform === "linux") {
    return [
      "/usr/bin/google-chrome",
      "/usr/bin/google-chrome-stable",
      "/usr/bin/chromium",
      "/usr/bin/chromium-browser",
    ];
  }
  return [];
}

function findChrome() {
  const candidates = [
    process.env.GEMINI_BOTGUARD_CHROME,
    ...platformChromeCandidates(),
  ].filter(Boolean);
  for (const candidate of candidates) {
    try {
      if (fs.existsSync(candidate)) return candidate;
    } catch (e) {}
  }
  return null;
}

function isGoogleDomain(domain) {
  const normalized = String(domain || "")
    .replace(/^\./, "")
    .toLowerCase();
  return normalized === "google.com" || normalized.endsWith(".google.com");
}

function cookieObjectsFromEntries(cookieEntries) {
  return cookieEntries
    .map((entry) => {
      if (!entry || typeof entry !== "object") return null;
      const name = typeof entry.name === "string" ? entry.name : "";
      const value = typeof entry.value === "string" ? entry.value : "";
      if (!name || !value) return null;
      const domain =
        typeof entry.domain === "string" && entry.domain
          ? entry.domain
          : ".google.com";
      const path =
        typeof entry.path === "string" && entry.path ? entry.path : "/";
      const secure = entry.secure !== false;
      const cookie = {
        name,
        value,
        secure,
        httpOnly: entry.httpOnly !== false,
        sameSite:
          typeof entry.sameSite === "string" && entry.sameSite
            ? entry.sameSite
            : secure
              ? "None"
              : "Lax",
      };
      const expires = Number(entry.expires);
      if (Number.isFinite(expires) && expires > 0) cookie.expires = expires;
      if (name.startsWith("__Host-")) {
        cookie.url = `https://${domain.replace(/^\./, "")}/`;
      } else {
        cookie.domain = domain;
        cookie.path = path;
      }
      return cookie;
    })
    .filter(Boolean);
}

function cookieObjects(cookieHeader, cookieEntries) {
  if (Array.isArray(cookieEntries) && cookieEntries.length) {
    return cookieObjectsFromEntries(cookieEntries);
  }
  const header = typeof cookieHeader === "string" ? cookieHeader : "";
  return header
    .split(";")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((pair) => {
      const idx = pair.indexOf("=");
      if (idx === -1) return null;
      const name = pair.slice(0, idx);
      const value = pair.slice(idx + 1);
      if (name.startsWith("__Host-")) {
        return {
          name,
          value,
          url: "https://accounts.google.com/",
          secure: true,
          httpOnly: true,
          sameSite: "None",
        };
      }
      let domain = ".google.com";
      if (name === "OSID" || name === "__Secure-OSID")
        domain = "gemini.google.com";
      if (name === "COMPASS") domain = ".gemini.google.com";
      return {
        name,
        value,
        domain,
        path: "/",
        secure: true,
        httpOnly: true,
        sameSite: "None",
      };
    })
    .filter(Boolean);
}

async function collectGoogleCookies(page) {
  try {
    const cookies = await page.context().cookies();
    return cookies
      .filter((cookie) => isGoogleDomain(cookie.domain))
      .map((cookie) => ({
        name: cookie.name,
        value: cookie.value,
        domain: cookie.domain,
        path: cookie.path,
        expires: typeof cookie.expires === "number" ? cookie.expires : -1,
        httpOnly: Boolean(cookie.httpOnly),
        secure: Boolean(cookie.secure),
        sameSite: cookie.sameSite || "None",
      }));
  } catch (error) {
    process.stderr.write(`BotGuard cookie export failed: ${String(error)}\n`);
    return [];
  }
}

async function finalizePage(page) {
  networkFrozen = true;
  await page
    .context()
    .setOffline(true)
    .catch(() => {});
  return await collectGoogleCookies(page);
}

function parseChallenge(raw) {
  const challenge = Array.isArray(raw[0]) ? raw[0] : raw;
  return {
    interpreterUrl: "https:" + challenge[2][3],
    interpreterHash: challenge[3],
    program: challenge[4],
    globalName: challenge[5] || "botguard",
  };
}

function waitForWaaExchange(page) {
  let resolveExchange;
  const exchangePromise = new Promise((resolve) => {
    resolveExchange = resolve;
  });
  page.on("response", async (response) => {
    if (!response.url().includes(WAA_CREATE_PATH)) return;
    try {
      const request = response.request();
      let requestKey = null;
      try {
        const body = JSON.parse(request.postData() || "[]");
        if (Array.isArray(body) && typeof body[0] === "string")
          requestKey = body[0];
      } catch (e) {}
      const headers = request.headers();
      const metadata = {
        url: response.url(),
        apiKey: headers["x-goog-api-key"] || "",
        requestKey,
        contentType: headers["content-type"] || "application/json+protobuf",
        userAgent: headers["x-user-agent"] || "",
      };
      const status = response.status();
      const text = await response.text();
      resolveExchange({ metadata, status, text });
    } catch (error) {
      resolveExchange({ error: String(error) });
    }
  });
  return exchangePromise;
}

async function fetchChallengeInPage(page, metadata) {
  const text = await page.evaluate(async (info) => {
    const res = await fetch(info.url, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": info.contentType,
        "x-goog-api-key": info.apiKey,
        ...(info.userAgent ? { "x-user-agent": info.userAgent } : {}),
        Origin: "https://gemini.google.com",
        Referer: "https://gemini.google.com/",
      },
      body: JSON.stringify([info.requestKey]),
    });
    const body = await res.text();
    if (res.status !== 200) {
      return {
        error: `WAA/Create failed with status ${res.status}: ${body.slice(0, 200)}`,
      };
    }
    return { text: body };
  }, metadata);
  if (text.error) throw new Error(text.error);
  return parseChallenge(JSON.parse(text.text));
}

async function createPage(
  browser,
  cookieHeader,
  cookieEntries,
  sessionOptions = {},
) {
  const contextOptions = {};
  if (sessionOptions.locale) contextOptions.locale = sessionOptions.locale;
  if (sessionOptions.timezone)
    contextOptions.timezoneId = sessionOptions.timezone;
  if (sessionOptions.userAgent)
    contextOptions.userAgent = sessionOptions.userAgent;
  const context = await browser.newContext(contextOptions);
  await context.route(/^https?:\/\//, (route) => {
    if (networkFrozen || ROTATE_COOKIES_RE.test(route.request().url())) {
      return route.abort();
    }
    return route.continue();
  });
  const cookies = cookieObjects(cookieHeader, cookieEntries);
  if (cookies.length) await context.addCookies(cookies);

  const page = await context.newPage();
  const exchangePromise = waitForWaaExchange(page);
  await page.goto(sessionOptions.pageUrl, {
    waitUntil: "domcontentloaded",
    timeout: 60000,
  });
  let exchange;
  try {
    exchange = await Promise.race([
      exchangePromise,
      new Promise((_, reject) =>
        setTimeout(
          () =>
            reject(
              new Error("Timed out waiting for the page WAA/Create request"),
            ),
          CHALLENGE_TIMEOUT_MS,
        ),
      ),
    ]);
  } catch (error) {
    await context.close().catch(() => {});
    throw new Error(
      "Could not observe WAA/Create traffic from the Gemini page; " +
        "the page may have changed its BotGuard bootstrap. " +
        String(error),
    );
  }
  if (exchange.error) {
    await context.close().catch(() => {});
    throw new Error(exchange.error);
  }
  const { metadata } = exchange;
  if (!metadata.url || !metadata.apiKey || !metadata.requestKey) {
    await context.close().catch(() => {});
    throw new Error(
      "Observed WAA/Create request is missing URL, API key or request key",
    );
  }
  if (exchange.status !== 200) {
    await context.close().catch(() => {});
    throw new Error(
      `WAA/Create failed with status ${exchange.status}: ${(exchange.text || "").slice(0, 200)}`,
    );
  }
  let challenge;
  try {
    challenge = parseChallenge(JSON.parse(exchange.text));
  } catch (error) {
    challenge = await fetchChallengeInPage(page, metadata);
  }
  const { globalName } = challenge;
  let vmReady = await page
    .waitForFunction(
      (name) => {
        const vm = window[name] || window.botguard;
        return Boolean(vm && typeof vm.a === "function");
      },
      globalName,
      { timeout: 15000 },
    )
    .then(() => true)
    .catch(() => false);
  if (!vmReady && challenge.interpreterUrl) {
    await page.addScriptTag({ url: challenge.interpreterUrl }).catch(() => {});
    vmReady = await page
      .waitForFunction(
        (name) => {
          const vm = window[name] || window.botguard;
          return Boolean(vm && typeof vm.a === "function");
        },
        globalName,
        { timeout: 15000 },
      )
      .then(() => true)
      .catch(() => false);
  }
  return { page, challenge };
}

async function initBotGuard(page, challenge) {
  const result = await page.evaluate(
    async ({ program, globalName }) => {
      const vm = window[globalName] || window.botguard;
      if (!vm || !vm.a) return { error: "BotGuard VM unavailable" };
      const noop = () => {};
      window.__bgSnapshot = null;
      const setup = (asyncSnapshotFunction) => {
        window.__bgSnapshot = asyncSnapshotFunction;
      };
      try {
        await vm.a(
          program,
          setup,
          true,
          undefined,
          noop,
          [[], []],
          undefined,
          false,
          [noop, noop, noop, noop, noop],
        );
        await new Promise((resolve) => setTimeout(resolve, 100));
        for (
          let i = 0;
          i < 50 && typeof window.__bgSnapshot !== "function";
          i++
        ) {
          await new Promise((resolve) => setTimeout(resolve, 100));
        }
        if (typeof window.__bgSnapshot !== "function")
          return { error: "BotGuard snapshot function unavailable" };
        // Warm up the VM so the first real request does not race with its
        // initial attestation state.
        await new Promise((resolve, reject) => {
          try {
            window.__bgSnapshot(
              () => resolve(true),
              [
                { qh: "0".repeat(64), cid: "", prqid: "", prsid: "" },
                undefined,
                undefined,
                undefined,
              ],
            );
          } catch (error) {
            reject(error);
          }
        });
        return { ok: true };
      } catch (error) {
        return { error: String(error) };
      }
    },
    { program: challenge.program, globalName: challenge.globalName },
  );
  if (!result.ok)
    throw new Error(result.error || "BotGuard initialization failed");
}

async function snapshot(page, message) {
  const salt = crypto.randomBytes(16).toString("hex");
  const queryText = message.queryText || "";
  const qh = crypto
    .createHash("sha256")
    .update(queryText + salt, "utf8")
    .digest("hex");
  const contentBinding = {
    qh,
    cid: message.conversationId || "",
    prqid: message.parentRequestId || "",
    prsid: message.parentResponseId || "",
  };
  const response = await page.evaluate(async (binding) => {
    if (typeof window.__bgSnapshot !== "function")
      return { error: "BotGuard snapshot function unavailable" };
    try {
      const value = await new Promise((resolve, reject) => {
        try {
          window.__bgSnapshot(
            (snapshotValue) => resolve(snapshotValue),
            [binding, undefined, undefined, undefined],
          );
        } catch (error) {
          reject(error);
        }
      });
      return { response: value };
    } catch (error) {
      return { error: String(error) };
    }
  }, contentBinding);
  if (response.error) throw new Error(response.error);
  return { response: response.response, salt };
}

function canRunHeadful() {
  if (process.platform === "linux")
    return Boolean(process.env.DISPLAY || process.env.WAYLAND_DISPLAY);
  return true;
}

async function launchBrowser(headless, proxyConfig) {
  const args = [
    "--disable-blink-features=AutomationControlled",
    "--no-sandbox",
    "--disable-dev-shm-usage",
  ];
  const chromePath = findChrome();
  const baseOptions = { headless, args };
  if (proxyConfig) baseOptions.proxy = proxyConfig;
  const attempts = [];
  if (chromePath) {
    attempts.push({ ...baseOptions, executablePath: chromePath });
  } else {
    attempts.push({ ...baseOptions, channel: "chrome" });
    attempts.push(baseOptions);
  }
  let lastError;
  for (const options of attempts) {
    try {
      return await chromium.launch(options);
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError;
}

async function startSession(
  cookieHeader,
  cookieEntries,
  proxyConfig,
  sessionOptions,
) {
  const requested =
    HEADLESS_ENV === "true" ? true : HEADLESS_ENV === "false" ? false : null;
  const modes =
    requested === null
      ? [true, ...(canRunHeadful() ? [false] : [])]
      : [requested];
  let lastError;
  for (const headless of modes) {
    let browser;
    try {
      networkFrozen = false;
      browser = await launchBrowser(headless, proxyConfig);
      const session = await createPage(
        browser,
        cookieHeader,
        cookieEntries,
        sessionOptions,
      );
      await initBotGuard(session.page, session.challenge);
      const cookies = await finalizePage(session.page);
      return { browser, page: session.page, cookies };
    } catch (error) {
      lastError = error;
      if (browser) await browser.close().catch(() => {});
      if (
        headless === true &&
        modes.length > 1 &&
        !/botguard|headless|vm/i.test(String(error))
      ) {
        break;
      }
    }
  }
  throw lastError;
}

async function main() {
  const shutdown = async () => {
    if (activeBrowser) await activeBrowser.close().catch(() => {});
    process.exit(0);
  };
  process.on("SIGTERM", shutdown);
  process.on("SIGINT", shutdown);

  const rl = readline.createInterface({
    input: process.stdin,
    terminal: false,
  });
  const lines = rl[Symbol.asyncIterator]();
  const first = await lines.next();
  if (first.done) return;
  let init;
  try {
    init = JSON.parse(String(first.value));
  } catch (error) {
    throw new Error("Invalid BotGuard sidecar init message");
  }
  if (!init || init.method !== "init") {
    throw new Error("BotGuard sidecar requires an init message first");
  }
  const initialCookie = typeof init.cookie === "string" ? init.cookie : "";
  const initialCookieEntries = Array.isArray(init.cookieEntries)
    ? init.cookieEntries
    : null;
  const proxyConfig = parseProxy(
    typeof init.proxy === "string" ? init.proxy : "",
  );
  const sessionOptions = {
    pageUrl: typeof init.url === "string" ? init.url : "",
    locale: typeof init.locale === "string" ? init.locale : "",
    timezone: typeof init.timezone === "string" ? init.timezone : "",
    userAgent: typeof init.userAgent === "string" ? init.userAgent : "",
  };
  if (!sessionOptions.pageUrl) {
    throw new Error("BotGuard sidecar init is missing the page URL");
  }

  const initialSession = await startSession(
    initialCookie,
    initialCookieEntries,
    proxyConfig,
    sessionOptions,
  );
  let { browser } = initialSession;
  activeBrowser = browser;
  let { page } = initialSession;
  let currentCookie = initialCookie;
  let currentCookieEntries = initialCookieEntries;

  async function rebuildPage() {
    if (page) {
      await page
        .context()
        .close()
        .catch(() => {});
    }
    networkFrozen = false;
    try {
      const session = await createPage(
        browser,
        currentCookie,
        currentCookieEntries,
        sessionOptions,
      );
      await initBotGuard(session.page, session.challenge);
      const cookies = await finalizePage(session.page);
      return { page: session.page, cookies };
    } catch (error) {
      await browser.close().catch(() => {});
      networkFrozen = false;
      const restarted = await startSession(
        currentCookie,
        currentCookieEntries,
        proxyConfig,
        sessionOptions,
      );
      browser = restarted.browser;
      activeBrowser = browser;
      return { page: restarted.page, cookies: restarted.cookies || [] };
    }
  }

  process.stdout.write(
    JSON.stringify({ ready: true, cookies: initialSession.cookies || [] }) +
      "\n",
  );
  while (true) {
    const next = await lines.next();
    if (next.done) break;
    const line = String(next.value);
    if (!line.trim()) continue;
    let message;
    try {
      message = JSON.parse(line);
    } catch (e) {
      continue;
    }
    if (message.method === "close") break;
    if (message.method !== "snapshot") continue;
    let pendingCookies = null;
    try {
      if (Array.isArray(message.cookieEntries)) {
        currentCookieEntries = message.cookieEntries;
      }
      if (typeof message.cookie === "string") {
        currentCookie = message.cookie;
      }
      let result;
      try {
        if (!page || (typeof page.isClosed === "function" && page.isClosed())) {
          throw new Error("BotGuard page is not available");
        }
        result = await snapshot(page, message);
      } catch (error) {
        // Recreate the page/VM once if the snapshot fails, then repeat the
        // bootstrap handshake and export the fresh cookies before freezing.
        const rebuilt = await rebuildPage();
        page = rebuilt.page;
        pendingCookies = rebuilt.cookies;
        result = await snapshot(page, message);
      }
      const response = { id: message.id, ...result };
      if (pendingCookies) response.cookies = pendingCookies;
      process.stdout.write(JSON.stringify(response) + "\n");
    } catch (error) {
      const response = { id: message.id, error: String(error) };
      if (pendingCookies) response.cookies = pendingCookies;
      process.stdout.write(JSON.stringify(response) + "\n");
    }
  }
  await browser.close().catch(() => {});
}

main().catch((error) => {
  process.stdout.write(
    JSON.stringify({ ready: false, error: String(error) }) + "\n",
  );
  process.exit(1);
});
