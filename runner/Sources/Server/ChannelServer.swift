import Core
import Foundation
import Network

/// The error of `ChannelServer.start`.
public enum ChannelServerError: Error, CustomStringConvertible {
    case portInUse(UInt16)
    case listen(String)

    public var description: String {
        switch self {
        case .portInUse(let p): return "port \(p) in use"
        case .listen(let what): return "cannot listen: \(what)"
        }
    }
}

/// Starts a TCP listener on 127.0.0.1:`port` (0 picks a free port) and returns when it is ready.
/// The listener gives each new connection to `accept` on `queue`. Throws `portInUse` when the port is busy.
func startLocalListener(port: UInt16, queue: DispatchQueue,
                        accept: @escaping (NWConnection) -> Void) throws -> NWListener {
    func mapError(_ error: Error) -> Error {
        if case NWError.posix(let code) = error, code == .EADDRINUSE { return ChannelServerError.portInUse(port) }
        return ChannelServerError.listen("\(error)")
    }
    let params = NWParameters.tcp
    params.allowLocalEndpointReuse = false
    params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port) ?? .any)
    let listener: NWListener
    do {
        listener = try NWListener(using: params)
    } catch {
        throw mapError(error)
    }
    // Only the first state change counts. The lock guards `failure` and `signalled`.
    let ready = DispatchSemaphore(value: 0)
    let lock = NSLock()
    var failure: Error?
    var signalled = false
    func signal(_ error: Error?) {
        lock.lock()
        defer { lock.unlock() }
        guard !signalled else { return }
        signalled = true
        failure = error
        ready.signal()
    }
    listener.stateUpdateHandler = { state in
        switch state {
        case .ready: signal(nil)
        case .failed(let e): signal(e)
        // A busy port gives `waiting` with EADDRINUSE. The listener does not recover.
        case .waiting(let e): signal(e)
        default: break
        }
    }
    listener.newConnectionHandler = accept
    listener.start(queue: queue)
    guard ready.wait(timeout: .now() + 10) == .success else {
        listener.cancel()
        throw ChannelServerError.listen("the listener is not ready after 10 s")
    }
    lock.lock()
    let error = failure
    lock.unlock()
    if let error {
        listener.cancel()
        throw mapError(error)
    }
    return listener
}

/// The JSON channel server on 127.0.0.1. Each connection has its own `Session`.
///
/// The idle timer starts when the server starts and each time the last client leaves. A new
/// client stops it. When it fires, the server calls `onIdleExit`.
public final class ChannelServer: @unchecked Sendable {
    /// The function that runs when no client is connected for `idleExit` seconds.
    public var onIdleExit: () -> Void = {}
    /// The port that the server listens on. It is set after `start` (useful with port 0).
    public private(set) var boundPort: UInt16 = 0

    private let engine: Engine
    private let port: UInt16
    private let idleExit: TimeInterval
    private let settings: CompleteSettings
    private let queue = DispatchQueue(label: "lbfim.channel")
    private var listener: NWListener?
    private var clients: [ObjectIdentifier: Client] = [:]
    private var idleTimer: DispatchWorkItem?

    public init(engine: Engine, port: UInt16, idleExit: TimeInterval, settings: CompleteSettings = CompleteSettings()) {
        self.engine = engine
        self.port = port
        self.idleExit = idleExit
        self.settings = settings
    }

    /// Starts to listen. Returns when the listener is ready. Throws `portInUse` when the port is busy.
    public func start() throws {
        let listener = try startLocalListener(port: port, queue: queue) { [weak self] conn in self?.accept(conn) }
        self.listener = listener
        boundPort = listener.port?.rawValue ?? port
        queue.async { self.armIdleTimer() }
    }

    /// Starts the idle timer again when no client is connected. Other servers (HTTP) call it for
    /// each request, so that their requests also keep the process alive.
    public func noteActivity() {
        queue.async {
            if self.clients.isEmpty && self.listener != nil { self.armIdleTimer() }
        }
    }

    /// Stops the listener and closes every connection.
    public func stop() {
        queue.sync {
            listener?.cancel()
            listener = nil
            idleTimer?.cancel()
            idleTimer = nil
            for c in clients.values { c.close() }
            clients = [:]
        }
    }

    // MARK: - Connections (all on `queue`)

    private func accept(_ conn: NWConnection) {
        idleTimer?.cancel()
        idleTimer = nil
        let client = Client(connection: conn, engine: engine, settings: settings, queue: queue) { [weak self] c in
            self?.remove(c)
        }
        clients[ObjectIdentifier(client)] = client
        client.start()
    }

    private func remove(_ c: Client) {
        guard clients.removeValue(forKey: ObjectIdentifier(c)) != nil else { return }
        if clients.isEmpty && listener != nil { armIdleTimer() }
    }

    private func armIdleTimer() {
        guard clients.isEmpty else { return }
        idleTimer?.cancel()
        let item = DispatchWorkItem { [weak self] in
            guard let self, self.clients.isEmpty, self.listener != nil else { return }
            self.idleTimer = nil
            self.onIdleExit()
        }
        idleTimer = item
        queue.asyncAfter(deadline: .now() + idleExit, execute: item)
    }
}

/// One connection: it reads frames, gives the messages to its session in order and sends replies.
private final class Client: @unchecked Sendable {
    private let connection: NWConnection
    private let session: Session
    private let queue: DispatchQueue
    private let onClose: (Client) -> Void
    private var stream = JSONStream()
    private var closed = false
    private let inbox: AsyncStream<ClientMessage>
    private let inboxInput: AsyncStream<ClientMessage>.Continuation

    init(connection: NWConnection, engine: Engine, settings: CompleteSettings, queue: DispatchQueue,
         onClose: @escaping (Client) -> Void) {
        self.connection = connection
        self.queue = queue
        self.onClose = onClose
        session = Session(engine: engine, settings: settings) { [connection] msg in
            connection.send(content: msg.encoded(), completion: .contentProcessed { _ in })
        }
        (inbox, inboxInput) = AsyncStream.makeStream(of: ClientMessage.self)
    }

    func start() {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled: self?.close()
            default: break
            }
        }
        connection.start(queue: queue)
        let session = self.session, inbox = self.inbox
        Task {
            for await m in inbox { await session.handle(m) }
            await session.close()
        }
        receive()
    }

    private func receive() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] data, _, isComplete, error in
            guard let self, !self.closed else { return }
            if let data, !data.isEmpty {
                do {
                    for v in try self.stream.append(data) {
                        if let m = ClientMessage.parse(v) { self.inboxInput.yield(m) }
                    }
                } catch {
                    FileHandle.standardError.write(Data("lbfim-server: closing a connection: \(error)\n".utf8))
                    self.close()
                    return
                }
            }
            if isComplete || error != nil {
                self.close()
            } else {
                self.receive()
            }
        }
    }

    /// Closes the connection and stops the session. Call it on `queue`.
    func close() {
        if closed { return }
        closed = true
        inboxInput.finish()
        let session = self.session
        Task { await session.close() }
        connection.cancel()
        onClose(self)
    }
}
