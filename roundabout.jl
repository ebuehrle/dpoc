using CSV, DataFrames
using MomentOpt, MosekTools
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

@polyvar t x[1:4] u[1:2]
f = [x[3:4]; u]
d = 3
φ = monomials([t;x],0:2d)

M = sum(DiracMeasure(x,collect(s)) for s in eachrow(D)) / size(D,1)
Q = let v = monomials(x,0:d)
    v'*inv(integrate.(v*v',M))*v
end

let v = monomials(x[1:2],0:d)
    q = v'*inv(integrate.(v*v',M))*v
    save("christoffel.pdf", Axis([
        Plots.Image((x,y)->log(q(x/20,y/20)),(-20,20),(-20,20));
        Plots.Quiver(
            20*D[1:50:end, "x"],
            20*D[1:50:end, "y"],
            20*D[1:50:end, "vx"]/3,
            20*D[1:50:end, "vy"]/3,
            style="-stealth, blue, no markers"
        );
        [Plots.Linear(20*m, style="white, solid, no markers") for m in map_ways]
    ], xmin=-20, xmax=20, ymin=-20, ymax=20, xlabel="Easting (m)", ylabel="Northing (m)", style="colorbar style={title=\$\\log\\Lambda\$}"))
end

m = GMPModel(Mosek.Optimizer)
@variable m μ  Meas([t;x;u],support=@set([t;x;u]'*[t;x;u]<=10))
@variable m μ0 Meas([t;x;u],support=@set([t;x;u]'*[t;x;u]<=10 && t==0))
@variable m μT Meas([t;x;u],support=@set([t;x;u]'*[t;x;u]<=10 && t==3))
@objective m Min Mom(Q,μ)
@constraint m [i=1:length(φ)] Mom.(differentiate(φ[i],t) + differentiate(φ[i],x)'*f, μ) == Mom.(φ[i], μT-μ0)
@constraint m Mom.(monomials(x,0:2d), μ0) .== integrate.(monomials(x,0:2d), DiracMeasure(x,[ 0.3,-0.5,0.0, 0.0]))
optimize!(m)

q = let v = monomials(x[1:2],0:d)
    v'*inv(integrate.(v*v',μ))*v
end
save("roundabout.pdf", Axis([
    Plots.Image((x,y)->1/q(x/20,y/20),(-20,20),(-20,20));
    Plots.Quiver(
        20*D[1:50:end, "x"],
        20*D[1:50:end, "y"],
        20*D[1:50:end, "vx"]/3,
        20*D[1:50:end, "vy"]/3,
        style="-stealth, blue, no markers"
    );
    Plots.Linear(vehicle(20*0.3,20*(-0.5),20*0.1,20*0.15,5,2), style="orange, no markers, solid");
    [Plots.Linear(20*m, style="white, solid, no markers") for m in map_ways]
], xmin=-20, xmax=20, ymin=-20, ymax=20, xlabel="Easting (m)", ylabel="Northing (m)", style="colorbar style={title=Density}"))
