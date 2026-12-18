/* BotGuard sidecar for Gemini Web.
 *
 * Runs the BotGuard interpreter in a real Chrome page via playwright-core.
 * The WAA API key, request key and challenge are captured from the page's own
 * WAA/Create traffic, so no Google build constants are hardcoded here. Each
 * sidecar process owns one browser context and one user's cookies.
 *
 * Communication is JSON-lines over stdin/stdout:
 *   -> {"method": "init", "cookie": "...", "proxy": "...", "url": "...",
 *       "locale": "...", "timezone": "...", "userAgent": "..."}
 *   -> {"id": 1, "method": "snapshot", "queryText": "...", ...}
 *   <- {"id": 1, "response": "!...", "salt": "..."}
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
let activeBrowser = null;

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

function cookieObjects(cookieHeader) {
  return cookieHeader
    .split(";")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((pair) => {
      const idx = pair.indexOf("=");
      if (idx === -1) return null;
      const name = pair.slice(0, idx);
      const value = pair.slice(idx + 1);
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

async function createPage(browser, cookieHeader, sessionOptions = {}) {
  const contextOptions = {};
  if (sessionOptions.locale) contextOptions.locale = sessionOptions.locale;
  if (sessionOptions.timezone)
    contextOptions.timezoneId = sessionOptions.timezone;
  if (sessionOptions.userAgent)
    contextOptions.userAgent = sessionOptions.userAgent;
  const context = await browser.newContext(contextOptions);
  const cookies = cookieObjects(cookieHeader);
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

async function startSession(cookieHeader, proxyConfig, sessionOptions) {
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
      browser = await launchBrowser(headless, proxyConfig);
      const session = await createPage(browser, cookieHeader, sessionOptions);
      await initBotGuard(session.page, session.challenge);
      return { browser, page: session.page };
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

  const { browser, page: initialPage } = await startSession(
    initialCookie,
    proxyConfig,
    sessionOptions,
  );
  activeBrowser = browser;
  let page = initialPage;
  let currentCookie = initialCookie;

  process.stdout.write(JSON.stringify({ ready: true }) + "\n");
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
    try {
      if (
        typeof message.cookie === "string" &&
        message.cookie !== currentCookie
      ) {
        currentCookie = message.cookie;
        const cookies = cookieObjects(currentCookie);
        try {
          if (cookies.length) await page.context().addCookies(cookies);
        } catch (error) {
          // Cookie values changed the browser rejected in-place; rebuild
          // the page/VM once with the refreshed header.
          await page
            .context()
            .close()
            .catch(() => {});
          const session = await createPage(
            browser,
            currentCookie,
            sessionOptions,
          );
          page = session.page;
          await initBotGuard(page, session.challenge);
        }
      }
      let result;
      try {
        result = await snapshot(page, message);
      } catch (error) {
        // Recreate the page/VM once if the snapshot fails.
        await page
          .context()
          .close()
          .catch(() => {});
        const session = await createPage(
          browser,
          currentCookie,
          sessionOptions,
        );
        page = session.page;
        await initBotGuard(page, session.challenge);
        result = await snapshot(page, message);
      }
      process.stdout.write(
        JSON.stringify({ id: message.id, ...result }) + "\n",
      );
    } catch (error) {
      process.stdout.write(
        JSON.stringify({ id: message.id, error: String(error) }) + "\n",
      );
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
