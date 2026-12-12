# Radiative widths with GI's 1985 photon operator (Table VI prescription) for the
# PDG modes GI did not tabulate, at PDG 2026 masses, on the solved GI states.
# Complements widths.tsv, whose radiative widths use MultipolePhotonEmission.
#
#   julia --project=. pdg/gi_photon.jl M72 M86 R38 ...     (from the atlas root)
# A ratio id R.. evaluates its numerator and denominator subjobs. Writes widths_gi.tsv.
LIBRARY_ONLY = true
include(joinpath(@__DIR__, "amplitudes.jl"))
using GIModel.QuarkModelTransitions: photon_momentum
const ALPHA = 1 / 137.035999
const MN = 0.93827

"Width in MeV from a GI PhotonEmission amplitude (E1/M2 in MeV^1/2, M1 moment in μN)."
function gi_width(amp, P, S)
    x = real(amp.value)
    amp.multipole == :M1 || return x^2
    q = photon_momentum(P.mass_GeV, S.mass_GeV)
    J = first(P.components).basis.J
    return 1e3 * ALPHA * x^2 * q^3 / ((2J + 1) * MN^2)
end

function gi_photon_width(psec, preal, pkey, pm, d, basis)
    P = state(psec, preal, pkey, pm, :photon, basis)
    total, n, mults = 0.0, 0, Symbol[]
    for rs in d.reals
        haskey(reps, (d.sector, rs)) || continue
        S = state(d.sector, rs, d.key, mass_of(d.sector, rs, d.key, d.mass), :photon, basis)
        S === nothing && continue
        isempty(intersect(Set(Iterators.flatten(flavor_pairs(P))), Set(Iterators.flatten(flavor_pairs(S))))) && continue
        amp = matrix_element(S, GI_PHOTON, P)
        total += gi_width(amp, P, S); n += 1; push!(mults, amp.multipole)
    end
    n == 0 && error("no daughter realization with the parent's flavors")
    return total * d.factor, join(unique(mults), ",")
end

jobs = Dict(first(split(l, '\t')) => split(l, '\t') for l in eachline(joinpath(HERE, "subjobs.tsv")))
out = open(joinpath(HERE, "widths_gi.tsv"), "w")
for id in ARGS, sub in (startswith(id, "R") ? (id * "n", id * "d") : (id,))
    f = jobs[sub]
    kind, psec, preal, pkey, pm, nd = f[2], f[3], f[4], f[5], parse(Float64, f[6]), parse(Int, f[7])
    ds = [Daughter(f[8+5i], f[9+5i], split(f[10+5i], ','), parse(Float64, f[11+5i]), parse(Float64, f[12+5i])) for i in 0:nd-1]
    kind == "radiative" || error("$sub is $kind")
    w, st = NaN, ""
    for basis in (:full, :sp)
        try
            w, m = gi_photon_width(psec, preal, pkey, pm, ds[1], basis); st = "ok $basis $m"; break
        catch e
            st *= " [$basis] " * first(split(sprint(showerror, e), '\n'))
        end
    end
    @printf("%-5s %-12s %.6g MeV  %s\n", sub, pkey, w, st)
    println(out, join((sub, w, st), '\t'))
end
close(out)
