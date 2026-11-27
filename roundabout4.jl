using CSV, DataFrames
using SumOfSquares, MosekTools
using MultivariateMoments
using DynamicPolynomials
using LinearAlgebra
using PGFPlots
using XML
include("vehicle.jl")

istype(way, type) = any(
    e.tag == "tag" && e["k"] == "type" && e["v"] == type for e in way.children)

map_node = XML.read("DR_DEU_Roundabout_OF.osm_xy", Node) |>
    (m -> m.children) |> first |>
    (m -> filter(e -> e.tag == "node", m.children)) .|>
    (m -> (m["id"] => [parse(Float64, m["x"]), parse(Float64, m["y"])])) |>
    Dict

map_ways = XML.read("DR_DEU_Roundabout_OF.osm_xy", Node) |>
    (m -> m.children) |> first |>
    (m -> filter(e -> e.tag == "way", m.children)) |>
    (m -> filter(e -> istype(e, "curbstone"), m)) .|>
    (w -> filter(e -> e.tag == "nd", w.children)) .|>
    (w -> stack(map_node[n["ref"]] for n in w)) .|>
    (w -> w .- [1000, 1000]) .|>
    (w -> w ./ 20)

D = CSV.read("vehicle_tracks_000.csv", DataFrame) |>
    (d -> d[:,["x","y","vx","vy"]]) |>
    (d -> d .- [1000 1000 0 0]) |>
    (d -> d ./ [20 20 20 20]) |>
    (d -> filter(e -> -1 <= e[1] <= 1, d)) |>
    (d -> filter(e -> -1 <= e[2] <= 1, d))

@polyvar x[1:4] u[1:2]
f = [x[3:4]; u]
d = 4
φ = monomials(x,0:2d)

M = sum(dirac(φ,(x.=>collect(s))...) for s in eachrow(D)) * (1/size(D,1))
Q = let v = monomials(x,0:d)
    v'*inv(expectation.(v*v',[M]))*v
end

m = SOSModel(Mosek.Optimizer)
@variable m V Poly(φ)
@objective m Max V(0.2,-1.0,0.0, 0.0) - V(-1.0, 0.8, 0.0, 0.0)
c = @constraint m differentiate(V,x)'*f >= -Q domain=@set([x;u]'*[x;u]<=10)
optimize!(m)

μ = dual(c)
q = let v = monomials(x[1:2],0:d)
    v'*inv(expectation.(v*v',[μ]))*v
end
save("roundabout4.pdf", Axis([
    Plots.Image((x,y)->1/q(x/20,y/20),(-20,20),(-20,20));
    Plots.Quiver(
        20*D[1:50:end, "x"],
        20*D[1:50:end, "y"],
        20*D[1:50:end, "vx"]/3,
        20*D[1:50:end, "vy"]/3,
        style="-stealth, blue, no markers"
    );
    Plots.Linear(vehicle( 0.2*20,-1.0*20, 0.0*20, 0.1*20,5,2), style="orange, no markers, solid");
    Plots.Linear(vehicle(-1.0*20, 0.8*20,-0.1*20, 0.05*20,5,2), style="red, no markers, solid");
    [Plots.Linear(20*m, style="white, solid, no markers") for m in map_ways]
], xmin=-20, xmax=20, ymin=-20, ymax=20, xlabel="Easting (m)", ylabel="Northing (m)", style="colorbar style={title=Density}"))
