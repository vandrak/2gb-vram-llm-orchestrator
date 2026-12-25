use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};
pub trait Backend: Send + Sync {
    fn post(
        &self,
        route: &str,
        payload: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<Vec<u8>, String>;
}
#[derive(Clone)]
pub struct HttpBackend {
    host: String,
    port: u16,
    prefix: String,
}
impl HttpBackend {
    pub fn new(url: &str) -> Result<Self, String> {
        let u = url
            .strip_prefix("http://")
            .ok_or("only http:// backend URLs are supported")?;
        let (authority, prefix) = u
            .split_once('/')
            .map(|(a, p)| (a, format!("/{p}")))
            .unwrap_or((u, String::new()));
        let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
            (
                h.to_string(),
                p.parse::<u16>().map_err(|_| "invalid backend port")?,
            )
        } else {
            (authority.to_string(), 80)
        };
        if host.is_empty() {
            return Err("empty backend host".into());
        }
        Ok(Self { host, port, prefix })
    }
}
impl Backend for HttpBackend {
    fn post(
        &self,
        route: &str,
        payload: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        let addr = format!("{}:{}", self.host, self.port)
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or("backend host did not resolve")?;
        let mut s = TcpStream::connect_timeout(&addr, timeout).map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        s.set_write_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        let body = payload.unwrap_or_default();
        write!(
            s,
            "POST {}{} HTTP/1.1\r
Host: {}\r
Connection: close\r
Content-Length: {}\r
Content-Type: application/json\r
\r
",
            self.prefix,
            route,
            self.host,
            body.len()
        )
        .map_err(|e| e.to_string())?;
        s.write_all(body).map_err(|e| e.to_string())?;
        let mut data = Vec::new();
        s.read_to_end(&mut data).map_err(|e| e.to_string())?;
        let head_end = data
            .windows(4)
            .position(|x| {
                x == b"\r
\r
"
            })
            .ok_or("invalid backend HTTP response")?;
        let header = String::from_utf8_lossy(&data[..head_end]);
        let status = header.lines().next().unwrap_or("");
        if !(status.contains(" 200 ") || status.ends_with(" 200")) {
            return Err(format!("backend returned {status}"));
        }
        Ok(data[head_end + 4..].to_vec())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Idle,
    Prefill,
    Saved,
    Switched,
    Restored,
    Decode,
    Fallback,
    Done,
}
pub fn should_handover(saved_prefill: f64, saved_decode: f64, swap: f64, kv_io: f64) -> bool {
    saved_prefill + saved_decode > swap + kv_io
}
struct TempGuard {
    path: PathBuf,
}
impl TempGuard {
    fn new(root: Option<&Path>) -> Result<Self, String> {
        let owned;
        let base = if let Some(r) = root {
            r
        } else {
            owned = std::env::temp_dir();
            &owned
        };
        fs::create_dir_all(base).map_err(|e| e.to_string())?;
        for n in 0..1000 {
            let path = base.join(format!("kv-handover-{}-{n}", std::process::id()));
            if fs::create_dir(&path).is_ok() {
                return Ok(Self { path });
            }
        }
        Err("cannot allocate temporary KV directory".into())
    }
    fn path(&self) -> &Path {
        &self.path
    }
}
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
pub struct HandoverProxy {
    pub cuda: Arc<dyn Backend>,
    pub vulkan: Arc<dyn Backend>,
    pub timeout: Duration,
    pub cost: (f64, f64, f64, f64),
    pub temp_root: Option<PathBuf>,
    pub state: Mutex<State>,
    request_lock: Mutex<()>,
}
impl HandoverProxy {
    pub fn new(
        cuda: Arc<dyn Backend>,
        vulkan: Arc<dyn Backend>,
        temp_root: Option<PathBuf>,
        timeout: Duration,
        cost: (f64, f64, f64, f64),
    ) -> Self {
        Self {
            cuda,
            vulkan,
            temp_root,
            timeout,
            cost,
            state: Mutex::new(State::Idle),
            request_lock: Mutex::new(()),
        }
    }
    fn set(&self, s: State) {
        if let Ok(mut g) = self.state.lock() {
            *g = s
        }
    }
    pub fn complete(&self, request: &[u8]) -> Result<Vec<u8>, String> {
        self.complete_with_cancel(request, &AtomicBool::new(false))
    }
    pub fn complete_with_cancel(
        &self,
        request: &[u8],
        cancelled: &AtomicBool,
    ) -> Result<Vec<u8>, String> {
        let _request_guard = self
            .request_lock
            .lock()
            .map_err(|_| "handover request lock poisoned")?;
        self.set(State::Idle);
        if !should_handover(self.cost.0, self.cost.1, self.cost.2, self.cost.3) {
            self.set(State::Fallback);
            return self
                .vulkan
                .post("/v1/chat/completions", Some(request), self.timeout);
        }
        let result = (|| {
            let dir = TempGuard::new(self.temp_root.as_deref())?;
            let kv = dir.path().join("slot-0.kv");
            self.set(State::Prefill);
            let prefill = self
                .cuda
                .post("/v1/internal/prefill", Some(request), self.timeout)?;
            if cancelled.load(Ordering::Relaxed) {
                return Err("request cancelled".into());
            }
            self.set(State::Saved);
            let payload = format!("{{\"filename\":{}}}", json_string(&kv.to_string_lossy()));
            let _ = self.cuda.post(
                "/slots/0?action=save",
                Some(payload.as_bytes()),
                self.timeout,
            )?;
            if cancelled.load(Ordering::Relaxed) {
                return Err("request cancelled".into());
            }
            if !kv.exists() {
                fs::write(&kv, &prefill).map_err(|e| e.to_string())?
            }
            self.set(State::Switched);
            self.set(State::Restored);
            self.vulkan.post(
                "/slots/0?action=restore",
                Some(payload.as_bytes()),
                self.timeout,
            )?;
            if cancelled.load(Ordering::Relaxed) {
                return Err("request cancelled".into());
            }
            self.set(State::Decode);
            self.vulkan
                .post("/v1/internal/decode", Some(request), self.timeout)
        })();
        match result {
            Ok(b) => {
                self.set(State::Done);
                Ok(b)
            }
            Err(_) => {
                self.set(State::Fallback);
                self.vulkan
                    .post("/v1/chat/completions", Some(request), self.timeout)
            }
        }
    }
}
fn json_string(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

pub fn cleanup_stale_kv_dirs(base_dir: &Path, max_age: Duration) -> Result<usize, String> {
    let now = std::time::SystemTime::now();
    let mut removed = 0usize;
    for entry in fs::read_dir(base_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.starts_with("kv-handover-") {
            continue;
        }
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        let modified = entry.metadata().and_then(|m| m.modified()).map_err(|e| e.to_string())?;
        let age = now.duration_since(modified).unwrap_or(Duration::from_secs(0));
        if age <= max_age {
            continue;
        }
        let path = entry.path();
        let res = if ft.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        match res {
            Ok(()) => removed += 1,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(removed)
}
fn read_request(stream: &mut TcpStream) -> Result<(String, String, Vec<u8>), String> {
    let mut data = Vec::new();
    let mut buf = [0u8; 4096];
    let end;
    loop {
        let n = stream.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("incomplete HTTP request".into());
        }
        data.extend_from_slice(&buf[..n]);
        if let Some(i) = data.windows(4).position(|w| {
            w == b"\r
\r
"
        }) {
            end = i + 4;
            break;
        }
        if data.len() > 65536 {
            return Err("HTTP headers too large".into());
        }
    }
    let headers = String::from_utf8_lossy(&data[..end]);
    let mut lines = headers.lines();
    let first = lines.next().ok_or("missing HTTP request line")?;
    let mut parts = first.split_whitespace();
    let method = parts.next().ok_or("missing method")?.to_string();
    let route = parts.next().ok_or("missing path")?.to_string();
    let len = lines
        .filter_map(|line| line.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .map(|(_, v)| {
            v.trim()
                .parse::<usize>()
                .map_err(|_| "invalid Content-Length")
        })
        .transpose()?
        .unwrap_or(0);
    if len > 8 * 1024 * 1024 {
        return Err("request body too large".into());
    }
    while data.len() < end + len {
        let n = stream.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("incomplete HTTP body".into());
        }
        data.extend_from_slice(&buf[..n])
    }
    Ok((method, route, data[end..end + len].to_vec()))
}
fn respond(stream: &mut TcpStream, status: &str, body: &[u8]) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r
Content-Type: application/json\r
Content-Length: {}\r
Connection: close\r
\r
",
        body.len()
    );
    let _ = stream.write_all(body);
}
fn handle(mut s: TcpStream, p: Arc<HandoverProxy>) {
    let _ = s.set_read_timeout(Some(p.timeout));
    let _ = s.set_write_timeout(Some(p.timeout));
    match read_request(&mut s) {
        Ok((method, route, _)) if method == "GET" && route == "/health" => respond(
            &mut s,
            "200 OK",
            b"{\"status\":\"ok\",\"service\":\"kv-handover-proxy\"}",
        ),
        Ok((method, route, body)) if method == "POST" && route == "/v1/chat/completions" => {
            match p.complete(&body) {
                Ok(b) => respond(&mut s, "200 OK", &b),
                Err(e) => respond(
                    &mut s,
                    "502 Bad Gateway",
                    format!("{{\"error\":{{\"message\":{}}}}}", json_string(&e)).as_bytes(),
                ),
            }
        }
        Ok((method, _, _)) if method != "GET" && method != "POST" => respond(
            &mut s,
            "405 Method Not Allowed",
            b"{\"error\":\"method not allowed\"}",
        ),
        Ok(_) => respond(&mut s, "404 Not Found", b"{\"error\":\"not found\"}"),
        Err(e) => respond(
            &mut s,
            "400 Bad Request",
            format!("{{\"error\":{{\"message\":{}}}}}", json_string(&e)).as_bytes(),
        ),
    }
}
pub fn serve(addr: &str, p: Arc<HandoverProxy>) -> Result<(), String> {
    let l = TcpListener::bind(addr).map_err(|e| e.to_string())?;
    for stream in l.incoming() {
        match stream {
            Ok(s) => {
                let q = p.clone();
                thread::spawn(move || handle(s, q));
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}
pub fn serve_from_args() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let (mut cuda, mut vulkan, mut listen, mut temp, mut timeout, mut cost) = (
        None,
        None,
        "127.0.0.1:8088".to_string(),
        None,
        30f64,
        (1., 1., 0.5, 0.5),
    );
    while let Some(k) = a.next() {
        let v = a.next().ok_or_else(|| format!("missing value for {k}"))?;
        match k.as_str() {
            "--cuda-url" => cuda = Some(v),
            "--vulkan-url" => vulkan = Some(v),
            "--listen" => listen = v,
            "--temp-dir" => temp = Some(PathBuf::from(v)),
            "--timeout" => timeout = v.parse().map_err(|_| "invalid timeout")?,
            "--saved-prefill" => cost.0 = v.parse().map_err(|_| "invalid saved-prefill")?,
            "--saved-decode" => cost.1 = v.parse().map_err(|_| "invalid saved-decode")?,
            "--swap" => cost.2 = v.parse().map_err(|_| "invalid swap")?,
            "--kv-io" => cost.3 = v.parse().map_err(|_| "invalid kv-io")?,
            _ => return Err(format!("unknown option {k}")),
        }
    }
    let c = Arc::new(HttpBackend::new(&cuda.ok_or("--cuda-url required")?)?) as Arc<dyn Backend>;
    let v =
        Arc::new(HttpBackend::new(&vulkan.ok_or("--vulkan-url required")?)?) as Arc<dyn Backend>;
    serve(
        &listen,
        Arc::new(HandoverProxy::new(
            c,
            v,
            temp,
            Duration::from_secs_f64(timeout),
            cost,
        )),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    struct Mock {
        name: &'static str,
        fail: Mutex<Option<String>>,
        timeout: Mutex<Option<String>>,
        calls: Mutex<Vec<String>>,
        writes: AtomicBool,
    }
    impl Mock {
        fn new(_root: &Path, name: &'static str) -> Self {
            Self {
                name,
                fail: Mutex::new(None),
                timeout: Mutex::new(None),
                calls: Mutex::new(vec![]),
                writes: AtomicBool::new(true),
            }
        }
    }
    impl Backend for Mock {
        fn post(&self, r: &str, p: Option<&[u8]>, _: Duration) -> Result<Vec<u8>, String> {
            self.calls.lock().unwrap().push(r.into());
            if self.fail.lock().unwrap().as_deref() == Some(r) {
                return Err("mock backend failure".into());
            }
            if self.timeout.lock().unwrap().as_deref() == Some(r) {
                return Err("mock timeout".into());
            }
            if r.ends_with("action=save") && self.writes.load(Ordering::Relaxed) {
                let s = String::from_utf8_lossy(p.unwrap());
                let start = s.find("\"filename\":\"").unwrap() + 12;
                let rest = &s[start..];
                let end = rest.find('"').unwrap();
                fs::write(&rest[..end], b"kv").unwrap()
            }
            Ok(format!("{{\"backend\":\"{}\",\"route\":\"{}\"}}", self.name, r).into_bytes())
        }
    }
    fn setup(cost: (f64, f64, f64, f64)) -> (PathBuf, Arc<Mock>, Arc<Mock>, HandoverProxy) {
        let root = std::env::temp_dir().join(format!(
            "rust-handover-test-{}-{}",
            std::process::id(),
            randless()
        ));
        fs::create_dir_all(&root).unwrap();
        let c = Arc::new(Mock::new(&root, "cuda"));
        let v = Arc::new(Mock::new(&root, "vulkan"));
        let p = HandoverProxy::new(
            c.clone(),
            v.clone(),
            Some(root.clone()),
            Duration::from_secs(1),
            cost,
        );
        (root, c, v, p)
    }
    fn randless() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    }
    #[test]
    fn http_backend_uses_local_mock_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut chunk = [0u8; 256];
            let body_end = loop {
                let n = socket.read(&mut chunk).unwrap();
                assert_ne!(n, 0);
                request.extend_from_slice(&chunk[..n]);
                if let Some(i) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
            };
            while request.len() < body_end + 2 {
                let n = socket.read(&mut chunk).unwrap();
                assert_ne!(n, 0);
                request.extend_from_slice(&chunk[..n]);
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .unwrap();
        });
        let backend = HttpBackend::new(&format!("http://{addr}")).unwrap();
        assert_eq!(
            backend
                .post("/probe", Some(b"{}"), Duration::from_secs(1))
                .unwrap(),
            b"ok"
        );
        server.join().unwrap();
    }
    #[test]
    fn cost_gate() {
        assert!(should_handover(2., 3., 1., 1.));
        assert!(!should_handover(1., 1., 1., 1.))
    }
    #[test]
    fn handover_and_cleanup() {
        let (r, _, _, p) = setup((2., 2., 1., 1.));
        let o = p.complete(b"{}").unwrap();
        assert!(String::from_utf8_lossy(&o).contains("internal/decode"));
        assert_eq!(*p.state.lock().unwrap(), State::Done);
        assert_eq!(fs::read_dir(&r).unwrap().count(), 0);
        let _ = fs::remove_dir(r);
    }
    #[test]
    fn cost_fallback() {
        let (r, _, v, p) = setup((1., 1., 1., 1.));
        p.complete(b"{}").unwrap();
        assert_eq!(*p.state.lock().unwrap(), State::Fallback);
        assert_eq!(*v.calls.lock().unwrap(), vec!["/v1/chat/completions"]);
        let _ = fs::remove_dir(r);
    }
    #[test]
    fn failure_fallback_and_cleanup() {
        let (r, c, _, p) = setup((3., 3., 1., 1.));
        *c.fail.lock().unwrap() = Some("/slots/0?action=save".into());
        p.complete(b"{}").unwrap();
        assert_eq!(*p.state.lock().unwrap(), State::Fallback);
        assert_eq!(fs::read_dir(&r).unwrap().count(), 0);
        let _ = fs::remove_dir(r);
    }
    #[test]
    fn timeout_fallback_and_cleanup() {
        let (r, _, v, p) = setup((3., 3., 1., 1.));
        *v.timeout.lock().unwrap() = Some("/v1/internal/decode".into());
        p.complete(b"{}").unwrap();
        assert_eq!(*p.state.lock().unwrap(), State::Fallback);
        assert_eq!(fs::read_dir(&r).unwrap().count(), 0);
        let _ = fs::remove_dir(r);
    }
    #[test]
    fn cancellation_fallback_and_cleanup() {
        let (r, _, _, p) = setup((3., 3., 1., 1.));
        let cancelled = AtomicBool::new(true);
        p.complete_with_cancel(b"{}", &cancelled).unwrap();
        assert_eq!(*p.state.lock().unwrap(), State::Fallback);
        assert_eq!(fs::read_dir(&r).unwrap().count(), 0);
        let _ = fs::remove_dir(r);
    }

    #[test]
    fn health_endpoint_returns_ok_json() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};

        let (r, _c, _v, p) = setup((1., 1., 1., 1.));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let proxy = Arc::new(p);
        let server = thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle(s, proxy);
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .write_all(b"GET /health HTTP/1.1\r
Host: localhost\r
Connection: close\r
\r
")
            .unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        server.join().unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("{\"status\":\"ok\",\"service\":\"kv-handover-proxy\"}"));
        let _ = fs::remove_dir(r);
    }

    #[test]
    fn cleanup_stale_kv_dirs_removes_only_old_kv_handover_entries() {
        let base = std::env::temp_dir().join(format!(
            "kv-cleanup-test-{}-{}",
            std::process::id(),
            randless()
        ));
        fs::create_dir_all(&base).unwrap();

        let stale_dir = base.join("kv-handover-stale-dir");
        let stale_file = base.join("kv-handover-stale-file.tmp");
        fs::create_dir_all(&stale_dir).unwrap();
        fs::write(stale_dir.join("slot-0.kv"), b"old").unwrap();
        fs::write(&stale_file, b"old").unwrap();

        // Ensure stale entries are older than threshold.
        std::thread::sleep(Duration::from_millis(120));

        let fresh_dir = base.join("kv-handover-fresh-dir");
        fs::create_dir_all(&fresh_dir).unwrap();
        fs::write(fresh_dir.join("slot-0.kv"), b"new").unwrap();

        let other_dir = base.join("other-dir");
        let other_file = base.join("other-file.tmp");
        fs::create_dir_all(&other_dir).unwrap();
        fs::write(&other_file, b"keep").unwrap();

        let removed = cleanup_stale_kv_dirs(&base, Duration::from_millis(60)).unwrap();
        assert_eq!(removed, 2);
        assert!(!stale_dir.exists());
        assert!(!stale_file.exists());
        assert!(fresh_dir.exists());
        assert!(other_dir.exists());
        assert!(other_file.exists());

        let _ = fs::remove_dir_all(base);
    }
}
