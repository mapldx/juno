import Foundation

struct JunoDispatchReceipt: Sendable {
    let q2K: UInt64
    let iq2S: UInt64
    let iq3XXS: UInt64
    let iq3S: UInt64
    let iq4XS: UInt64
    let iq2XS: UInt64

    var total: UInt64 {
        q2K + iq2S + iq3XXS + iq3S + iq4XS + iq2XS
    }

    var verifiedFormats: [String] {
        var formats: [String] = []
        if q2K > 0 {
            formats.append("Q2_K")
        }
        if iq2S > 0 {
            formats.append("IQ2_S")
        }
        if iq3XXS > 0 {
            formats.append("IQ3_XXS")
        }
        if iq3S > 0 {
            formats.append("IQ3_S")
        }
        if iq4XS > 0 {
            formats.append("IQ4_XS")
        }
        if iq2XS > 0 {
            formats.append("IQ2_XS")
        }
        return formats
    }

    init(_ result: juno_benchmark_result) {
        q2K = result.q2_k_dispatch_count
        iq2S = result.iq2_s_dispatch_count
        iq3XXS = result.iq3_xxs_dispatch_count
        iq3S = result.iq3_s_dispatch_count
        iq4XS = result.iq4_xs_dispatch_count
        iq2XS = result.iq2_xs_dispatch_count
    }
}
