"""Optional calibration-only TPE search over supported reversible video modifiers."""
from __future__ import annotations
import math


class AdaptiveSearch:
    def __init__(self,budget,basis):
        if type(budget) is not int or not 8<=budget<=64:
            raise ValueError("trial budget must be 8–64")
        import optuna
        self.optuna=optuna
        self.budget=budget
        self.issued=0
        self.rank=0 if basis is None else basis.shape[1]
        self.study=optuna.create_study(directions=["minimize"]*4,
            sampler=optuna.samplers.TPESampler(seed=20261206,n_startup_trials=6))
    def ask(self):
        if self.issued>=self.budget:
            raise ValueError("search budget exhausted")
        trial=self.study.ask()
        self.issued+=1
        kinds=["residual_gain","mix_gain","pole_shift"]
        if self.rank:kinds.append("contrast_projection")
        kind=trial.suggest_categorical("kind",kinds)
        params={"kind":kind}
        if kind=="residual_gain":
            params["factor"]=trial.suggest_float("residual_factor",.75,1.25)
        elif kind=="mix_gain":
            params["band"]=trial.suggest_categorical("mix_band",["early","middle","late"])
            params["factor"]=trial.suggest_float("mix_factor",.85,1.15)
        elif kind=="pole_shift":
            params["band"]=trial.suggest_categorical("pole_band",["early","middle","late"])
            params["shift"]=trial.suggest_float("pole_shift",-.15,.15)
        else:
            params["rank"]=trial.suggest_int("rank",1,self.rank)
            params["strength"]=trial.suggest_float("strength",.1,.5)
        return trial,params
    def tell(self,ticket,values):
        if len(values)!=4 or not all(math.isfinite(v) for v in values):
            raise ValueError("four finite calibration metrics required")
        self.study.tell(ticket,values)
    def fail(self,ticket):
        self.study.tell(ticket,state=self.optuna.trial.TrialState.FAIL)
