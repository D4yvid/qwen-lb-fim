import Core
import Foundation
import LBF
import Runner

extension Fixtures {
    /// Decodes the JSON fixture `relative`. Throws `MissingFixture` when the file does not exist.
    public static func json(_ relative: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: url(relative)))
    }

    /// The tiny model `tiny/model.lbf` on a new Metal context.
    /// The default contexts are small, so the tests stay fast.
    public static func tinyModel(kvBits: Int = 8, maxContext: Int = 4096, slots: Int = 2,
                                 ruleContext: Int = Model.defaultRuleContext,
                                 batchSize: Int = Model.defaultBatchSize) throws -> Model {
        let file = try LBFFile(url: url("tiny/model.lbf"))
        return try Model(file: file, context: MetalContext(), kvBits: kvBits, maxContext: maxContext, slots: slots,
                         ruleContext: ruleContext, batchSize: batchSize)
    }
}

extension JSONValue {
    /// The list of numbers under `key`, as token ids.
    public func ids(_ key: String) -> [Int32] {
        (self[key]?.array ?? []).map { Int32($0.int!) }
    }

    /// The list of lists of numbers under `key`, as token ids.
    public func ids2(_ key: String) -> [[Int32]] {
        (self[key]?.array ?? []).map { row in (row.array ?? []).map { Int32($0.int!) } }
    }

    /// The list of numbers under `key`.
    public func floats(_ key: String) -> [Float] {
        (self[key]?.array ?? []).map { $0.float! }
    }

    /// The list of lists of numbers under `key`.
    public func floats2(_ key: String) -> [[Float]] {
        (self[key]?.array ?? []).map { row in (row.array ?? []).map { $0.float! } }
    }

    /// The number as a `Float`, else nil.
    public var float: Float? {
        if case .number(let n) = self { return Float(n) }
        return nil
    }
}
