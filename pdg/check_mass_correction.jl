# Check: widths at PDG masses from relabelled states (amplitudes.jl) against the
# documented route, model-mass amplitudes × mass_correction_factor at the PDG
# momentum, with the width formula 1000 q / (2π(2J+1)) Σ|M|² at that momentum.
#   julia --project=. pdg/check_mass_correction.jl

using GIModel, GIModel.QuarkModelTransitions
using Serialization, Printf, LinearAlgebra

struct Rep
    sector::String
    real::String
    key::String
    full::Union{Nothing,PhysicalState}
    sp::Union{Nothing,PhysicalState}
end

const HERE = @__DIR__
const CACHE = joinpath(HERE, "..", "cache", "states.jls")
params, mq = load_parameters_and_quark_masses(default_parameters_path())
reps = deserialize(CACHE)

const MESH = collect(0.005:0.005:40.0)   # GeV⁻¹, as in the atlas
const PRUNE = 1e-4                       # strong pass only
const RAD_DROP = 1e-8

remesh(ps::PhysicalState, drop, m) = PhysicalState(ps.label, m,
    [(basis = c.basis, coefficient = c.coefficient, wave = sample_wave(c.wave, MESH))
     for c in ps.components if abs(c.coefficient) >= drop]; provenance = ps.provenance)

const CACHE_STATES = Dict{Tuple{String,String,String,Symbol,Float64,Symbol},Union{Nothing,PhysicalState}}()
"State of (sector, realization, key) at mass m (GeV), for :strong or :photon, :full or :sp basis."
function state(sec, real, key, m, purpose::Symbol, basis::Symbol)
    get!(CACHE_STATES, (sec, real, key, purpose, m, basis)) do
        r = reps[(sec, real)][key]
        ps = basis == :full ? r.full : r.sp
        ps === nothing && return nothing
        remesh(ps, purpose == :strong ? PRUNE : RAD_DROP, m)
    end
end

const PI_MASS = Dict("+" => 0.13957039, "-" => 0.13957039, "0" => 0.1349768)
const K_MASS = Dict("+" => 0.493677, "-" => 0.493677, "0" => 0.497611, "0bar" => 0.497611)
"PDG mass with charge-specific values for π and K."
function mass_of(sec, real, key, m)
    sec == "ud" && key == "1^1S_0" && return PI_MASS[real]
    sec == "K" && key == "1^1S_0" && return K_MASS[real]
    return m
end

# emitted pseudoscalars, in the atlas order (rank: π 0, K 1, η 2, η′ 3)
const EMITTED = [("ud", "+", "1^1S_0", 0), ("ud", "-", "1^1S_0", 0), ("ud", "0", "1^1S_0", 0),
    ("K", "+", "1^1S_0", 1), ("K", "0", "1^1S_0", 1), ("K", "-", "1^1S_0", 1), ("K", "0bar", "1^1S_0", 1),
    ("iso", "0", "1^1S_0:q", 2), ("iso", "0", "1^1S_0:s", 3)]
emitted_index(sec, real, key) = something(findfirst(e -> e[1:3] == (sec, real, key), EMITTED), 0)

flavor_pairs(ps) = Set(c.basis.flavors for c in ps.components)
function flavor_allowed(P, S, E)
    for (a, b) in flavor_pairs(P), (x, y) in flavor_pairs(S), (z, w) in flavor_pairs(E)
        (z == a && w == x && y == b) && return true
        (w == b && z == y && x == a) && return true
    end
    return false
end

const UNIT_G = PseudoscalarEmission(1.0, 0.0, mq)
const UNIT_H = PseudoscalarEmission(0.0, 1.0, mq)
const OP = PseudoscalarEmission(4.2657, 3.2078, mq)   # nominal global couplings
pcm(M, m1, m2) = sqrt((M^2 - (m1 + m2)^2) * (M^2 - (m1 - m2)^2)) / (2M)
model_mass(sec, real, key) = reps[(sec, real)][key].full.mass_GeV
CASES = [  # (label, parent (sec, real, key, PDG mass), surviving, emitted)
    ("ρ⁺ → π⁺π⁰", ("ud", "+", "1^3S_1", 0.77526), ("ud", "+", "1^1S_0", 0.13957), ("ud", "0", "1^1S_0", 0.13498)),
    ("b1⁺ → ωπ⁺", ("ud", "+", "1^1P_1", 1.2295), ("iso", "0", "1^3S_1:q", 0.78266), ("ud", "+", "1^1S_0", 0.13957)),
    ("f2 → π⁺π⁻", ("iso", "0", "1^3P_2:q", 1.2754), ("ud", "+", "1^1S_0", 0.13957), ("ud", "-", "1^1S_0", 0.13957)),
    ("K2*⁺ → K⁰π⁺", ("K", "+", "1^3P_2", 1.4273), ("K", "0", "1^1S_0", 0.49761), ("ud", "+", "1^1S_0", 0.13957)),
    ("K*(1680)⁺ → K⁰π⁺", ("K", "+", "1^3D_1", 1.718), ("K", "0", "1^1S_0", 0.49761), ("ud", "+", "1^1S_0", 0.13957)),
    ("ρ3⁺ → π⁺π⁰", ("ud", "+", "1^3D_3", 1.6888), ("ud", "+", "1^1S_0", 0.13957), ("ud", "0", "1^1S_0", 0.13498)),
]
@printf("%-18s %10s %10s %12s %12s %10s\n", "decay", "q_model", "q_PDG", "Γ relabel", "Γ factor", "rel. diff")
for (lab, p, s, e) in CASES
    # relabelled (PDG masses)
    P, S, E = state(p[1:3]..., p[4], :strong, :full), state(s[1:3]..., s[4], :strong, :full), state(e[1:3]..., e[4], :strong, :full)
    Γrel = decay_width(TwoMesonChannel(S, E), OP, P)
    # documented route: states at model masses, factor per partial wave at q_PDG
    Pm = state(p[1:3]..., model_mass(p[1:3]...), :strong, :full)
    Sm = state(s[1:3]..., model_mass(s[1:3]...), :strong, :full)
    Em = state(e[1:3]..., model_mass(e[1:3]...), :strong, :full)
    ch = TwoMesonChannel(Sm, Em)
    qm = Pm.mass_GeV > Sm.mass_GeV + Em.mass_GeV ? pcm(Pm.mass_GeV, Sm.mass_GeV, Em.mass_GeV) : NaN
    qp = pcm(p[4], s[4], e[4])
    Γfac = try
        ref = matrix_element(ch, OP, Pm)
        amps = [ref[w] * mass_correction_factor(ch, OP, Pm; target_momentum = qp, partial_wave = w) for w in partial_waves(ref)]
        1000 * qp / (2π * (2 * ref.initial.J + 1)) * sum(abs2, amps)
    catch err
        println("   ", lab, ": ", first(split(sprint(showerror, err), '\n'))); NaN
    end
    @printf("%-18s %10.4f %10.4f %12.5g %12.5g %10.2e\n", lab, qm, qp, Γrel, Γfac, abs(Γfac / Γrel - 1))
end
