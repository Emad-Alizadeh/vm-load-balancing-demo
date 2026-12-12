function results = run_demo(outdir, budget, seeds, makePlots)
% RUN_DEMO  Compare GPC reconstruction, scheduling GA, and TLBO.
%   run_demo                       default experiment and plots
%   run_demo('results_quick',300,[11 29],false)  quick, no graphics
%   Standalone: no Optimization or Statistics toolbox required.
    root = fileparts(mfilename('fullpath'));
    if nargin < 1 || isempty(outdir), outdir = fullfile(root,'results_matlab'); end
    if nargin < 2 || isempty(budget), budget = 3000; end
    if nargin < 3 || isempty(seeds), seeds = [11 29 47 71 101]; end
    if nargin < 4, makePlots = true; end
    validateattributes(budget, {'numeric'}, {'scalar','integer','>=',51});
    validateattributes(seeds, {'numeric'}, {'vector','real','finite','integer','nonnegative','<=',2^32-1});
    if numel(unique(seeds)) ~= numel(seeds), error('Seeds must be unique.'); end
    previous = rng;
    restore_rng = onCleanup(@() rng(previous)); %#ok<NASGU>
    p = dlmread(fullfile(root,'data','processing_ms.csv'),',');
    raw = dlmread(fullfile(root,'data','setup_ms.csv'),',');
    [n,m] = size(p);
    assert(n == 60 && m == 6 && isequal(size(raw), [m*n,n]), 'Unexpected fixture dimensions.');
    setup = zeros(n,n,m);
    for v=1:m, setup(:,:,v)=raw((v-1)*n+(1:n),:); end
    if ~exist(outdir,'dir'), mkdir(outdir); end
    methods = {'GPC-reconstructed','GA','TLBO'};
    traces = zeros(budget,3,numel(seeds));
    best = cell(3,numel(seeds));
    for si=1:numel(seeds)
        rng(seeds(si),'twister');
        initial = rand(50,n+m-1);
        for ai=1:3
            rng(seeds(si),'twister');
            [traces(:,ai,si),best{ai,si}] = optimize(ai,initial,budget,p,setup);
        end
    end
    assert(all(isfinite(traces(:))) && all(reshape(diff(traces,1,1)<=0,[],1)), 'Invalid traces.');
    assert(all(reshape(bsxfun(@eq,traces(50,:,:),traces(50,1,:)),[],1)), 'Unpaired starts.');
    trialFile = open_csv(outdir,'trials.csv','method,seed,evaluations,makespan_ms');
    traceFile = open_csv(outdir,'traces.csv','method,seed,evaluation,best_makespan_ms');
    sumFile = open_csv(outdir,'summary.csv','method,trials,median_ms,min_ms,max_ms');
    scheduleFile = open_csv(outdir,'example_schedules.csv','method,seed,vm,position,task,start_ms,finish_ms');
    close_all = onCleanup(@() close_files([trialFile traceFile sumFile scheduleFile])); %#ok<NASGU>
    med = median(traces,3);
    for ai=1:3
        vals = reshape(traces(end,ai,:),1,[]);
        fprintf(sumFile,'%s,%d,%.15g,%.15g,%.15g\n',methods{ai},numel(seeds),median(vals),min(vals),max(vals));
        for si=1:numel(seeds)
            fprintf(trialFile,'%s,%d,%d,%.15g\n',methods{ai},seeds(si),budget,vals(si));
            for k=1:budget
                fprintf(traceFile,'%s,%d,%d,%.15g\n',methods{ai},seeds(si),k,traces(k,ai,si));
            end
        end
        [actual,rows] = objective(best{ai,1},p,setup);
        assert(actual==vals(1) && isequal(sort(rows(:,3))',(1:n)), 'Invalid example schedule.');
        for k=1:n
            fprintf(scheduleFile,'%s,%d,%d,%d,%d,%.15g,%.15g\n',methods{ai},seeds(1),rows(k,:));
        end
    end
    results = struct('methods',{methods},'seeds',seeds,'traces',traces,'bestKeys',{best});
    if makePlots
        try
            f = figure('Visible','off','Color','w');
            close_plot = onCleanup(@() close(f)); %#ok<NASGU>
            plot(1:budget,med,'LineWidth',1.8); grid on
            xlabel('Objective evaluations (includes initialization)');
            ylabel('Median best-so-far makespan (ms)');
            title('VM scheduling demo: 60 tasks, 6 VMs');
            legend(methods,'Location','northeast','Interpreter','none');
            print(f,fullfile(outdir,'convergence.png'),'-dpng','-r160');
        catch err
            warning('CSV outputs saved; plot unavailable: %s',err.message);
        end
    end
    fprintf('Completed %d runs on the 60-task / 6-VM fixture. Results: %s\n',3*numel(seeds),outdir);
end

function [history,bestX] = optimize(method,pop,budget,p,setup)
    [np,d]=size(pop); used=0; best=inf; bestX=pop(1,:); history=zeros(budget,1);
    costs=inf(np,1);
    for i=1:np, costs(i)=score(pop(i,:)); end
    while used<budget
        switch method
            case 1
                % Keep the best among the incumbent, base move, swap, and inversion.
                for i=1:np
                    if used>=budget, break; end
                    old=pop(i,:); keep=old; c=costs(i);
                    v0=rand; mu=1+9*rand;
                    displacement=v0^2/(2*9.8*(sind(14)+mu*cosd(14)));
                    movement=v0^2/(2*9.8*sind(14));
                    moved=clip((old+displacement).*(movement*(rand(1,d)-0.5)));
                    mask=rand(1,d)<=0.5; mask(randi(d))=true;
                    moved(~mask)=old(~mask);
                    cm=score(moved);
                    if cm<c, keep=moved; c=cm; end
                    anchor=keep;
                    ix=randperm(d,2); swapped=anchor; swapped(ix)=swapped(fliplr(ix));
                    cs=score(swapped);
                    if cs<c, keep=swapped; c=cs; end
                    inv=inversion(anchor); ci=score(inv);
                    if ci<c, keep=inv; c=ci; end
                    pop(i,:)=keep; costs(i)=c;
                end
            case 2
                % Use the thesis GA's tournament selection, with no GUI prompt.
                extra=zeros(np, d); ec=inf(np,1);
                for i=1:2:40
                    a=tournament(costs); b=tournament(costs);
                    [y,z]=cross(pop(a,:),pop(b,:));
                    extra(i,:)=clip(y); extra(i+1,:)=clip(z);
                    ec(i)=score(extra(i,:)); ec(i+1)=score(extra(i+1,:));
                end
                for i=41:50
                    y=pop(randi(np),:); ix=randperm(d,round(0.6*d));
                    y(ix)=y(ix)+0.1*randn(size(ix)); extra(i,:)=clip(y);
                    ec(i)=score(extra(i,:));
                end
                [pop,costs]=local_pass(pop,costs,@score);
                allPop=[pop;extra]; allCosts=[costs;ec];
                [~,order]=sortrows([allCosts,(1:numel(allCosts))'],[1 2]);
                pop=allPop(order(1:np),:); costs=allCosts(order(1:np));
            case 3
                meanX=mean(pop,1); [~,iBest]=min(costs); teacher=pop(iBest,:);
                for i=1:np
                    cand=clip(pop(i,:)+rand*randi(2)*(teacher-meanX)); c=score(cand);
                    if c<costs(i), pop(i,:)=cand; costs(i)=c; end
                end
                for i=1:np
                    j=randi(np-1); if j>=i, j=j+1; end
                    diff=pop(i,:)-pop(j,:); if costs(i)>=costs(j), diff=-diff; end
                    cand=clip(pop(i,:)+rand*randi(2)*diff); c=score(cand);
                    if c<costs(i), pop(i,:)=cand; costs(i)=c; end
                end
                [pop,costs]=local_pass(pop,costs,@score);
        end
    end

    function v=score(x)
        if used>=budget, v=inf; return; end
        v=objective(x,p,setup);
        used=used+1;
        if v<best, best=v; bestX=x; end
        history(used)=best;
    end
end

function [p,c]=local_pass(p,c,score)
    [np,d]=size(p);
    for i=1:np
        for k=1:5
            y=p(i,:);
            if randi(2)==1, y=inversion(y);
            else, j=randi(d); y(j)=1-y(j); end
            v=score(y);
            if v<c(i), p(i,:)=y; c(i)=v; end
        end
    end
end

function ix=tournament(c)
    options=randperm(numel(c),5); [~,it]=min(c(options)); ix=options(it);
end

function [y,z]=cross(a,b)
    d=numel(a);
    switch randi(3)
        case 1
            q=randi(d-1); y=[a(1:q) b(q+1:end)]; z=[b(1:q) a(q+1:end)];
        case 2
            q=sort(randperm(d,2)); idx=q(1)+1:q(2); y=a; z=b;
            y(idx)=b(idx); z(idx)=a(idx);
        otherwise
            alpha=-0.1+1.2*rand(1,d);
            y=alpha.*a+(1-alpha).*b; z=alpha.*b+(1-alpha).*a;
    end
end

function y=inversion(x)
    ix=sort(randperm(numel(x),2)); y=x; y(ix(1):ix(2))=x(ix(2):-1:ix(1));
end

function x=clip(x), x=min(max(x,0),1); end

function [f,rows]=objective(keys,p,setup)
    [n,m]=size(p);
    [~,q]=sortrows([keys(:),(1:numel(keys))'],[1 2]); % explicit tie-break
    q=q(:)'; bounds=[0,find(q>n),n+m];
    ends=zeros(1,m);
    if nargout>1, rows=zeros(n,5); at=0; end
    for v=1:m
        part=q(bounds(v)+1:bounds(v+1)-1);
        if isempty(part), continue; end
        dur=p(part,v); pauses=zeros(numel(part),1);
        if numel(part)>1
            map=sub2ind([n,n,m],part(1:end-1),part(2:end),repmat(v,1,numel(part)-1));
            pauses(2:end)=reshape(setup(map),[],1);
        end
        ft=cumsum(dur+pauses); ends(v)=ft(end);
        if nargout>1
            idx=at+(1:numel(part)); at=at+numel(part);
            rows(idx,:)=[repmat(v,numel(part),1),(1:numel(part))',part(:),ft-dur,ft];
        end
    end
    f=max(ends);
end

function f=open_csv(outdir,name,header)
    [f,msg]=fopen(fullfile(outdir,name),'w'); assert(f>=0,'%s',msg); fprintf(f,'%s\n',header);
end

function close_files(ids)
    for id=ids, fclose(id); end
end
