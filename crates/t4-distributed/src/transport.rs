//! The transport layer: a process group as a full mesh of framed TCP
//! connections.
//!
//! * [`Group`] — the transport-independent surface every collective is
//!   written against (send/recv between ranks);
//! * [`TcpGroup`] — the real thing: N OS processes, each holding one
//!   framed TCP connection per peer (a full mesh over `127.0.0.1`).
//!   Rendezvous is retry-based — every rank binds its own listener first,
//!   then connects to the higher-ranked peers with bounded retries, so no
//!   startup ordering is assumed;
//! * [`InMemoryGroup`] — the same surface over in-process mailboxes, for
//!   unit tests of the protocol without spawning processes.
//!
//! Every message is a frame: `[u32 BE length][payload]`. Sockets carry read
//! and write timeouts so a dead peer surfaces as a loud error instead of an
//! infinite hang.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use t4_core::{Error, Result};

/// The transport-independent process-group surface. Every collective in
/// [`crate::collectives`] is a function over a `&dyn Group`, so the same
/// ring/broadcast code runs over TCP between real processes or over the
/// in-memory mailboxes in tests.
///
/// `Send + Sync` because collectives use one scoped thread per rank
/// (full-duplex ring steps); every backend is therefore safe to share
/// across those worker threads.
pub trait Group: Send + Sync {
    /// Number of participating processes.
    fn world_size(&self) -> usize;
    /// This process's rank (0..world_size).
    fn rank(&self) -> usize;
    /// Send `bytes` to rank `dest` (one frame).
    fn send(&self, dest: usize, bytes: &[u8]) -> Result<()>;
    /// Receive the next frame from rank `src`.
    fn recv(&self, src: usize) -> Result<Vec<u8>>;
}

/// Socket timeouts: a hung or dead peer must fail loudly, never hang the
/// trainer forever.
const IO_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a rank retries connecting to a peer's listener during
/// rendezvous (peers may still be starting up).
const CONNECT_WINDOW: Duration = Duration::from_secs(120);

fn io_err(stage: &str, e: std::io::Error) -> Error {
    Error::Io(format!("ddp transport: {stage}: {e}"))
}
/// Write one length-prefixed frame.
fn write_frame(stream: &mut TcpStream, bytes: &[u8]) -> Result<()> {
    let len = u32::try_from(bytes.len()).map_err(|_| {
        Error::InvalidArgument(format!("ddp frame too large: {} bytes", bytes.len()))
    })?;
    stream.write_all(&len.to_be_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()?;
    Ok(())
}

/// Read one length-prefixed frame.
fn read_frame(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > 512 * 1024 * 1024 {
        return Err(Error::Io(format!(
            "ddp transport: frame length {len} exceeds the 512 MiB cap"
        )));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

/// One peer connection, split into independently-locked send and receive
/// halves (two `dup`'d handles of the same socket, like `TcpStream::split`)
/// — full-duplex ring steps can then send to `next` and receive from
/// `prev` concurrently even when `next == prev` (world 2).
struct PeerLink {
    send: Mutex<TcpStream>,
    recv: Mutex<TcpStream>,
}

impl PeerLink {
    fn new(stream: TcpStream) -> Result<PeerLink> {
        let send = stream.try_clone().map_err(|e| io_err("try_clone", e))?;
        Ok(PeerLink {
            send: Mutex::new(send),
            recv: Mutex::new(stream),
        })
    }
}

/// A full mesh over TCP: one framed connection per (self, peer) pair,
/// split into locked send/recv halves (the collectives use one scoped
/// thread per rank for full-duplex ring steps, so the group must be
/// shareable, and world-2 rings send and receive on the same peer
/// concurrently).
pub struct TcpGroup {
    world: usize,
    rank: usize,
    /// One connection per peer, indexed by peer rank (slot `rank` unused).
    links: Vec<Option<PeerLink>>,
}

impl TcpGroup {
    /// Build the mesh. Every rank binds a listener on `port_base + rank`
    /// first (so its own endpoint exists before any connect attempt), then
    /// connects to every higher-ranked peer, retrying inside the window —
    /// connections to lower-ranked peers are accepted on the listener.
    /// This makes rendezvous order-free: whoever starts late is found by
    /// the retry loop, whoever starts early waits on the accept.
    pub fn build(world: usize, rank: usize, port_base: u16) -> Result<TcpGroup> {
        Self::build_on(world, rank, port_base, "127.0.0.1")
    }

    /// Same as [`TcpGroup::build`] with an explicit host (defaults to
    /// loopback — the validated path; real network interfaces are the same
    /// code with the host named).
    pub fn build_on(world: usize, rank: usize, port_base: u16, host: &str) -> Result<TcpGroup> {
        if world == 0 {
            return Err(Error::InvalidArgument(
                "TcpGroup::build: world_size must be >= 1".into(),
            ));
        }
        if rank >= world {
            return Err(Error::InvalidArgument(format!(
                "TcpGroup::build: rank {rank} out of range for world_size {world}"
            )));
        }
        if world == 1 {
            return Ok(TcpGroup {
                world,
                rank,
                links: vec![],
            });
        }

        let my_port = port_base + rank as u16;
        let listener = TcpListener::bind((host, my_port))
            .map_err(|e| io_err(&format!("bind {host}:{my_port} (rank {rank})"), e))?;

        let mut links: Vec<Option<PeerLink>> = (0..world).map(|_| None).collect();

        // Accept connections from every lower-ranked peer. Ordering: peers
        // with lower rank connect to us; each carries its rank in the first
        // frame. Lower ranks also accept AFTER binding — both directions
        // proceed independently, with the listener backlogging.
        let deadline = Instant::now() + CONNECT_WINDOW;
        let mut accepted = 0usize;
        while accepted < rank {
            if Instant::now() > deadline {
                return Err(Error::Io(format!(
                    "ddp rendezvous: rank {rank} accepted {accepted}/{rank} peers within \
                     the window — did every process start?"
                )));
            }
            listener
                .set_nonblocking(true)
                .map_err(|e| io_err("listener nonblocking", e))?;
            match listener.accept() {
                Ok((stream, _)) => {
                    stream
                        .set_nonblocking(false)
                        .map_err(|e| io_err("accepted stream blocking", e))?;
                    let mut stream = stream;
                    let hello = read_frame(&mut stream)?;
                    let peer = decode_hello(&hello)?;
                    if peer >= world || links[peer].is_some() {
                        return Err(Error::InvalidArgument(format!(
                            "ddp rendezvous: bogus hello from rank {peer} (world {world})"
                        )));
                    }
                    stream
                        .set_read_timeout(Some(IO_TIMEOUT))
                        .and_then(|_| stream.set_write_timeout(Some(IO_TIMEOUT)))
                        .map_err(|e| io_err("timeouts", e))?;
                    links[peer] = Some(PeerLink::new(stream)?);
                    accepted += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(io_err("accept", e)),
            }
        }

        // Connect to every higher-ranked peer with retries.
        for (peer, slot) in links.iter_mut().enumerate().skip(rank + 1) {
            let addr = format!("{host}:{}", port_base + peer as u16);
            let stream = loop {
                if Instant::now() > deadline {
                    return Err(Error::Io(format!(
                        "ddp rendezvous: rank {rank} could not reach {addr} within the \
                         window — did every process start?"
                    )));
                }
                match TcpStream::connect(&addr) {
                    Ok(s) => break s,
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            };
            let mut stream = stream;
            let hello = encode_hello(rank);
            write_frame(&mut stream, &hello)?;
            stream
                .set_read_timeout(Some(IO_TIMEOUT))
                .and_then(|_| stream.set_write_timeout(Some(IO_TIMEOUT)))
                .map_err(|e| io_err("timeouts", e))?;
            *slot = Some(PeerLink::new(stream)?);
        }
        drop(listener);

        Ok(TcpGroup { world, rank, links })
    }

    /// Build from the conventional environment variables
    /// (`T4_DDP_WORLD` / `T4_DDP_RANK` / `T4_DDP_PORT`) — the variables the
    /// multi-process tests and the example launcher export. Missing or
    /// unparsable variables are a loud error, never a guess.
    pub fn from_env() -> Result<TcpGroup> {
        let read = |name: &str| -> Result<String> {
            std::env::var(name).map_err(|_| {
                Error::InvalidArgument(format!(
                    "TcpGroup::from_env: ${name} is not set — the launcher must export \
                     T4_DDP_WORLD, T4_DDP_RANK and T4_DDP_PORT"
                ))
            })
        };
        let world: usize = read("T4_DDP_WORLD")?
            .parse()
            .map_err(|_| Error::InvalidArgument("T4_DDP_WORLD is not a usize".into()))?;
        let rank: usize = read("T4_DDP_RANK")?
            .parse()
            .map_err(|_| Error::InvalidArgument("T4_DDP_RANK is not a usize".into()))?;
        let port: u16 = read("T4_DDP_PORT")?
            .parse()
            .map_err(|_| Error::InvalidArgument("T4_DDP_PORT is not a u16".into()))?;
        TcpGroup::build(world, rank, port)
    }

    fn link(&self, peer: usize) -> Result<&PeerLink> {
        links_lock(&self.links, self.rank, peer)
    }
}

fn links_lock(links: &[Option<PeerLink>], me: usize, peer: usize) -> Result<&PeerLink> {
    links.get(peer).and_then(|l| l.as_ref()).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "ddp transport: no link to rank {peer} (self = rank {me}) — is the world \
                 consistent across processes?"
        ))
    })
}

fn encode_hello(rank: usize) -> Vec<u8> {
    rank.to_be_bytes().to_vec()
}

fn decode_hello(bytes: &[u8]) -> Result<usize> {
    if bytes.len() != 8 {
        return Err(Error::InvalidArgument(
            "ddp rendezvous: malformed hello frame".into(),
        ));
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(bytes);
    Ok(usize::from_be_bytes(b))
}

impl Group for TcpGroup {
    fn world_size(&self) -> usize {
        self.world
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn send(&self, dest: usize, bytes: &[u8]) -> Result<()> {
        // A blocking send to a peer that is not receiving could fill the
        // socket buffer and block forever; the write timeout turns that into
        // an error. Collectives that risk simultaneous large sends use
        // `exchange` (full-duplex) instead.
        let mut s = self
            .link(dest)?
            .send
            .lock()
            .map_err(|_| Error::Io("ddp transport: poisoned link lock".into()))?;
        write_frame(&mut s, bytes)
    }

    fn recv(&self, src: usize) -> Result<Vec<u8>> {
        let mut s = self
            .link(src)?
            .recv
            .lock()
            .map_err(|_| Error::Io("ddp transport: poisoned link lock".into()))?;
        read_frame(&mut s)
    }
}

// ---------------------------------------------------------------------
// In-memory backend (unit tests of the protocol, no processes)
// ---------------------------------------------------------------------

/// One blocking mailbox: frames queue up; an empty mailbox parks the
/// receiver on a condition variable until a frame (or the timeout)
/// arrives — the in-memory image of a socket.
#[derive(Default)]
struct Inbox {
    queue: Mutex<VecDeque<Vec<u8>>>,
    signal: Condvar,
}

/// The full mailbox grid: `grid[receiver][sender]` — every ordered pair
/// has its own queue, so `recv(src)` is always the oldest frame *from that
/// source*, like a dedicated connection per peer.
struct Mailboxes {
    grid: Vec<Vec<Inbox>>,
}

impl Mailboxes {
    fn new(world: usize) -> Mailboxes {
        Mailboxes {
            grid: (0..world)
                .map(|_| (0..world).map(|_| Inbox::default()).collect())
                .collect(),
        }
    }
}

/// A group whose ranks are in-process mailboxes: rank r's `send(d, ..)`
/// enqueues into the (d, r) mailbox; rank r's `recv(src)` pops the oldest
/// frame from its (r, src) mailbox, waiting (bounded) if empty — exactly
/// a socket's semantics. Because send-returns-on-enqueue and
/// recv-blocks-until-frame match the TCP backend, the *same collective
/// code* can be driven by one thread per rank in unit tests, exactly like
/// real processes over TCP; the multi-process integration suite then
/// validates the same protocols end to end over the wire.
pub struct InMemoryGroup {
    world: usize,
    rank: usize,
    shared: Arc<Mailboxes>,
    recv_timeout: Duration,
}

impl InMemoryGroup {
    /// Create all `world` handles at once (they share the mailbox set),
    /// with the default receive timeout.
    pub fn spawn(world: usize) -> Vec<InMemoryGroup> {
        Self::spawn_with_timeout(world, Duration::from_secs(60))
    }

    /// Create the handles with an explicit receive timeout (tests use
    /// short timeouts when asserting the empty-mailbox error).
    pub fn spawn_with_timeout(world: usize, recv_timeout: Duration) -> Vec<InMemoryGroup> {
        let shared = Arc::new(Mailboxes::new(world));
        (0..world)
            .map(|rank| InMemoryGroup {
                world,
                rank,
                shared: Arc::clone(&shared),
                recv_timeout,
            })
            .collect()
    }
}

impl Group for InMemoryGroup {
    fn world_size(&self) -> usize {
        self.world
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn send(&self, dest: usize, bytes: &[u8]) -> Result<()> {
        if dest >= self.world {
            return Err(Error::InvalidArgument(format!(
                "InMemoryGroup::send: dest {dest} out of range (world {})",
                self.world
            )));
        }
        let mut queue = self.shared.grid[dest][self.rank].queue.lock().unwrap();
        queue.push_back(bytes.to_vec());
        drop(queue);
        self.shared.grid[dest][self.rank].signal.notify_one();
        Ok(())
    }

    fn recv(&self, src: usize) -> Result<Vec<u8>> {
        if src >= self.world {
            return Err(Error::InvalidArgument(format!(
                "InMemoryGroup::recv: src {src} out of range (world {})",
                self.world
            )));
        }
        let inbox = &self.shared.grid[self.rank][src];
        let mut queue = inbox.queue.lock().unwrap();
        let deadline = Instant::now() + self.recv_timeout;
        loop {
            if let Some(frame) = queue.pop_front() {
                return Ok(frame);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::Io(format!(
                    "in-memory group: rank {} waited {}ms for a frame from rank {src} — the
                     ranks are out of protocol step or a peer died",
                    self.rank,
                    self.recv_timeout.as_millis()
                )));
            }
            let (q, _timeout) = inbox
                .signal
                .wait_timeout(queue, deadline - now)
                .map_err(|_| Error::Io("in-memory group: poisoned mailbox".into()))?;
            queue = q;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_mesh_delivers_frames_in_order() {
        let g = InMemoryGroup::spawn_with_timeout(3, Duration::from_millis(50));
        g[0].send(1, b"alpha").unwrap();
        g[0].send(1, b"beta").unwrap();
        g[2].send(1, b"gamma").unwrap();
        assert_eq!(g[1].recv(0).unwrap(), b"alpha");
        assert_eq!(g[1].recv(2).unwrap(), b"gamma");
        assert_eq!(g[1].recv(0).unwrap(), b"beta");
        // An empty mailbox errors after the (short, test) timeout —
        // inter-source order is per-peer FIFO, and a missing peer surfaces
        // as a loud error instead of a silent nothing.
        assert!(g[1].recv(0).is_err());
    }

    #[test]
    fn in_memory_range_checks() {
        let g = InMemoryGroup::spawn(2);
        assert!(g[0].send(5, b"x").is_err());
        assert!(g[0].recv(7).is_err());
        assert_eq!(g[0].world_size(), 2);
        assert_eq!(g[0].rank(), 0);
    }

    #[test]
    fn tcp_group_world_one_is_connectionless() {
        let g = TcpGroup::build(1, 0, 0).unwrap();
        assert_eq!(g.world_size(), 1);
        assert_eq!(g.rank(), 0);
    }

    #[test]
    fn tcp_group_validates_world_and_rank() {
        assert!(TcpGroup::build(0, 0, 0).is_err());
        assert!(TcpGroup::build(2, 2, 0).is_err());
    }

    #[test]
    fn tcp_group_from_env_requires_all_three_variables() {
        // No variables set (the common case): a loud error naming them.
        let saved: Vec<(String, String)> = ["T4_DDP_WORLD", "T4_DDP_RANK", "T4_DDP_PORT"]
            .iter()
            .filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v)))
            .collect();
        for k in ["T4_DDP_WORLD", "T4_DDP_RANK", "T4_DDP_PORT"] {
            std::env::remove_var(k);
        }
        let err = TcpGroup::from_env().err().unwrap().to_string();
        assert!(err.contains("T4_DDP_WORLD"), "{err}");
        for (k, v) in saved {
            std::env::set_var(k, v);
        }
    }

    #[test]
    fn hello_frames_round_trip() {
        let h = encode_hello(7);
        assert_eq!(decode_hello(&h).unwrap(), 7);
        assert!(decode_hello(&[1, 2, 3]).is_err());
    }
}
