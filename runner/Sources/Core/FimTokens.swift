/// The FIM token ids of the tokenizer: `<|repo_name|>`, `<|file_sep|>`, `<|fim_prefix|>`,
/// `<|fim_suffix|>`, `<|fim_middle|>` and `<|endoftext|>`. The `.lbf` config holds them.
public struct FimTokens: Codable, Equatable, Sendable {
    public var rep: Int32
    public var sep: Int32
    public var pre: Int32
    public var suf: Int32
    public var mid: Int32
    public var eot: Int32

    public init(rep: Int32, sep: Int32, pre: Int32, suf: Int32, mid: Int32, eot: Int32) {
        self.rep = rep
        self.sep = sep
        self.pre = pre
        self.suf = suf
        self.mid = mid
        self.eot = eot
    }
}
