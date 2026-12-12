# Cross-evaluate the complete 0.125 and 0.0625 pm maximum-posterior fit states.
import IMAPDOAS as I
using InstrumentOperator, LinearAlgebra, Statistics, TOML
BLAS.set_num_threads(1)
const BAND = "weak_co2_band"

function select_run(template, step_nm)
    settings = TOML.parsefile(template)
    oco = settings["oco"]
    oco["frames"] = [4043,4256]
    oco["footprints"] = [2,3]
    oco["window_grid_step_nm"][BAND] = step_nm
    mktemp(dirname(template)) do path, io
        TOML.print(io,settings); flush(io)
        I.read_run(path)
    end
end

function saved_fits(product, scenes)
    I.h5open(product, "r") do file
        ids = read(file, "prior_audit/sounding_ids")
        Dict(scene.sounding_id => begin
            i = only(findall(==(scene.sounding_id),ids))
            fit = file["soundings/$i/$BAND/1"]
            read(I.attributes(fit)["status"]) == "converged" || error("unsuccessful fit")
            fields = (:state,:names,:modeled,:radiance,:noise_sigma,:detector_pixel,:detector_nm,:mask)
            values = NamedTuple{fields}(Tuple(read(fit,string(key)) for key in fields))
            merge(values,(ref=only(read(fit,"columns/$BAND.CO2/reference_vertical_column")),
                          dry=only(read(fit,"columns/$BAND.CO2/dry_air_column"))))
        end for scene in scenes)
    end
end

function forward(scene, fit)
    j = only(findall(g -> length(g)==1 && only(g).window.id==BAND, scene.groups))
    group = scene.groups[j]
    window = only(group)
    linear, states = I.layout(group)
    p = length(linear)
    @assert fit.names == vcat(linear, [s.id for s in states])
    @assert linear == ["$BAND.P$i" for i in 0:3]
    @assert window.window.continuum isa I.AfterILS
    args = I.group_inputs(group, scene, Dict();acceptance=I.DEFAULT_FIT_ACCEPTANCE)
    @assert vec(args.y) == fit.radiance
    @assert vec(args.noise) == fit.noise_sigma
    @assert vec(I.valid_channel.(args.y,args.noise)) == Bool.(fit.mask)
    I.simulate(scene,fit.state[1:p],fit.state[p+1:end];group=j)
end

rms(v) = sqrt(mean(abs2,v))
cosine(a,b) = dot(a,b)/(norm(a)*norm(b))

function check(template, directory)
    scenes = [I.prepare(select_run(template, step)) for step in (0.000125,0.0000625)]
    fits = [saved_fits(joinpath(directory,"grid_$(pm)pm.h5"),group) for (group,pm) in zip(scenes,(0.125,0.0625))]
    open(joinpath(directory,"weak_grid_forward.csv"),"w") do summary
      open(joinpath(directory,"weak_grid_forward_channels.csv"),"w") do channels
        println(summary,"sounding_id,frame,footprint,channels,max_replay_error_coarse_sigma,max_replay_error_fine_sigma,grid_at_coarse_state_rms_sigma,state_on_fine_grid_rms_sigma,path_coarse_cosine,path_coarse_pearson,path_coarse_opposite_fraction,grid_at_fine_state_rms_sigma,state_on_coarse_grid_rms_sigma,path_fine_cosine,path_fine_pearson,path_fine_opposite_fraction,reoptimized_spectrum_rms_sigma,coarse_residual_rms_sigma,fine_residual_rms_sigma")
        println(channels,"sounding_id,pixel,noise_sigma,coarse_grid_coarse_state,coarse_grid_fine_state,fine_grid_coarse_state,fine_grid_fine_state")
        for (coarse,fine) in zip(scenes...)
          id = coarse.sounding_id
          @assert fine.sounding_id==id
          x,y = (fit[id] for fit in fits)
          for k in (:names,:radiance,:noise_sigma,:detector_pixel,:detector_nm,:mask,:ref,:dry)
              @assert getproperty(x,k)==getproperty(y,k)
          end
          A,C = forward(coarse,x), forward(coarse,y)
          B,D = forward(fine,x), forward(fine,y)
          m = Bool.(x.mask)
          normalize(v) = v[m]./x.noise_sigma[m]
          ea,ed = maximum(abs,normalize(A-x.modeled)), maximum(abs,normalize(D-y.modeled))
          max(ea,ed)<1e-6 || error("same-grid reproduction failed at $id: $((ea,ed))")
          gc,sf,gf,sc,total = normalize(B-A), normalize(D-B), normalize(D-C), normalize(C-A), normalize(D-A)
          @assert isapprox(gc+sf,total;atol=1e-10) && isapprox(gf+sc,total;atol=1e-10)
          stats = (id,coarse.frame,coarse.footprint,count(m),ea,ed,
              rms(gc),rms(sf),cosine(gc,sf),cor(gc,sf),mean(gc.*sf .< 0),
              rms(gf),rms(sc),cosine(gf,sc),cor(gf,sc),mean(gf.*sc .< 0),rms(total),
              rms(normalize(x.radiance-A)),rms(normalize(y.radiance-D)))
          println(summary,join(stats,','))
          for i in findall(m)
              println(channels,join((id,x.detector_pixel[i],x.noise_sigma[i],A[i],C[i],B[i],D[i]),','))
          end
        end
      end
    end
end
length(ARGS) == 2 || error("usage: gas_grid_weak_forward.jl SUBSET.toml WEAK_REFINEMENT_DIRECTORY")
check(abspath(ARGS[1]), abspath(ARGS[2]))
