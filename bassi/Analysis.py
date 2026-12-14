"""
bassi analysis object 

Francisco


"""


import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from matplotlib.pylab import subplots
import matplotlib.pyplot as plt
import geopandas as gpd
from json import dump

from .Functions import ABC, Create_S0_A0, alpha_beta,Mag_Dis, obj_fun_sig, makedir, Create_Covariance, Mw
from .Gibbs_Hybrid import HODG_sampler
from .TN import GetMuSig
import ast


class analysis:
    """
        Event: Event object describing the Event data.
        folder_name: name of the folder to save analysis data
 
        Regarding displacement data U, contained in Event:
        Sn: Standard deviation in north direction
        Se: Standard deviation in east direction
        Sv: Standard deviation in vertical direction

        Regarding the prior truncation for the displacements
        s_supp: tuple containing support for slip along strike direction
        d_supp: tuple containing support for slip along dip direction

        synt_data: True if data to analyze is synthetic, 
            false if data to analyze is real (default False)

        beta1: Prior precision for strike component, default is 1
        beta2: Prior precision for dip component, default is 0.2 
    """
    def __init__(self, Event, name, Sn, Se, Sv, s_supp, d_supp, 
                 synt=False,  beta1=1.,beta2=0.2 ):
        self.Event = Event
        self.Sd = (Sn,Se,Sv)
        self.beta = (beta1,beta2)
        self.s_supp = s_supp
        self.d_supp = d_supp
        self.Fault = self.Event.Fault
        self.output_dir = Event.wkdir + name + "/"
        makedir(self.output_dir)
        
        self.synt = synt
        if self.synt:
            self.U = self.Event.U_synt
        else:
            self.U = self.Event.U
        self.Sigma, self.A = Create_Covariance(nsli = self.Event.nsli,
                     rotang = self.Fault.rot_ang, Sn=self.Sd[0], Se=self.Sd[1], Sv=self.Sd[2])
            

    def loglikelihood( self, theta):
        """loglikelihood U|D ~ N(TD,S); A = inv(S).
        T and S are computed through Event object
        parameters.
        Parameters
        ----------
        theta: D vector in likelihood function
        Returns
        ----------        path_la_sali = path_la + "output/"  # Path to save the initial state for future simulations

        likelihood evaluated at D=theta."""
        # =============================================================================
        # Likelihood U|D ~ N(TD,S); A = inv(S)
        # =============================================================================
        ymu = self.U - (self.Event.T @ theta)
        return -0.5 * (ymu @ self.A @ ymu)

    def logLike_old( self, theta, U0, T):
        """logLikelihood U|D ~ N(TD,S); A = inv(S).  S is computed through Event object
        parameters. T and U0 are read as parameterres = minimize( obj, x0=0.0)s.
        Parameters
        ----------
        theta: D vector in likelihood function
        T: Traction Matrix
        U0:  O0bservations data. Must be a flatten array and directions should be
        along fault direction
        Returns
        ----------
        likelihood evaluated at D=theta."""
        Sigma, A = Create_Covariance(nsli = self.Event.nsli,
        rotang = self.Event.Fault.rot_ang, Sn=self.Sd[0], Se=self.Sd[1], Sv=self.Sd[2])
        mu = np.dot(T, theta)
        ymu = U0 - mu
        return -0.5 * ABC(ymu, A, ymu)
    
    def Post_aux(self, la1, la2, sig2_betar = 0.01, prior=False):
        """
        Function to compute the posterior mean and posterior covariance matrix of
        the multivariate truncated normal distribution.
        Parameters        path_la_sali = path_la + "output/"  # Path to save the initial state for future simulations

        ----------
        la1 : float
            Correlation length for the strike component.
        la2 : float
            Correlation length for the dip component.
        sig2_betar : float
            Variance in definition of prior Covariance Matrix
        If prior=True, Post is the prior, to simulate from the prior
        
        Returns
        -------
            Posterior mean and posterior covariancres = minimize( obj, x0=0.0)e matrix.
        """
        

        # Discretized FM operator built with the subfault tractions and areas
        T = self.Event.T
        self.la1 = la1
        self.la2 = la2
        
        
        # =============================================================================
        # Priors D ~ N(mu,sig_beta^2 * S0); S0 = B⁻WCWB⁻ = inv(BWC⁻WB)
        # =============================================================================
        self.S0, self.A0 = Create_S0_A0(la1=la1, la2=la2,
                              ni=self.Event.Fault.rows(),nj=self.Event.Fault.cols(),
                              si=self.Event.Fault.sfsize[0], sj=self.Event.Fault.sfsize[1],
                              W_m=self.Event.Fault.WeightMat(),
                              beta1=self.beta[0], beta2=self.beta[1]) # Prior Covariance and Precision matrix

        
        #  Computing the hyperparameters for the prior distribution of sig_beta^2.
        nobs=len(self.U)
        par_pri = alpha_beta( self.A0, T, self.U, nobs)
        TS_0T = T @ self.S0 @ T.T #ABC(T, S0, T.T)
        x01 = np.array([par_pri[1]/(par_pri[0]+1)])        
        res = minimize( obj_fun_sig, x01, args=(TS_0T, par_pri, self.Sigma, self.U), bounds=[(1e-12,1)])
        # Capella: Vamos a experimentar con una sig2_beta constante
        #          Cricelio la calcula aqui, pero su valos depende fuertemente 
        #         Test_analysis.d_supp[0] de la1 y la2 haciendose pequeña en la misma region que el dic             
        if ( sig2_betar == None ):
            sig2_beta = res.x[0] # 0.0004
        else:
            sig2_beta = sig2_betar
#        sig2_beta = max(sig2_beta, 1e-2)
        print("Sigma^2_beta = %s" %sig2_beta)
        x = np.array([la1, la2, sig2_beta])
        # Save the estimated variance 
        with open( self.output_dir + "Variances.txt", 'a') as outfile:
            np.savetxt(outfile, x.reshape((1,len(x))), fmt=['%-3.0f','%-3.0f','%-7.10f'])        
        outfile.close()
        
        
        ### ****************************  ********************************
        ### Make the correction, to actually have the prior *mean* = 0
        ### mu is just a location parameter, not the mean
        ### see https://en.wikipedia.org/wiki/Truncated_normal_distribution 
        #Let $\alpha = (a-\mu)/\sigma$ and $\beta = (b-\mu)/\sigma$. Then:
        #$$
        #E[X \mid a<X<b ] = \mu -  \sigma\frac{\varphi(\beta) - \varphi(\alpha)}{\Phi(\beta)-\Phi(\alpha)}
        #$$

##**********
#        d_s_mu0, d_s_sig = GetMuSig( a=self.s_supp[0], b=self.s_supp[1], mn=0.0)
#        d_d_mu0, d_d_sig = GetMuSig( a=self.d_supp[0], b=self.d_supp[1], mn=0.0) #mn es media 0

        self.mu0 = np.zeros(T.shape[1])
#*******
        #sig2_beta = (max( d_s_sig, d_d_sig))**2
        #print("Sigma^2_beta = %s" %sig2_beta)
        # Dejamos por el momento la varianza como la calculo Fransciso y Antonio
        # Y también mu = 0
        # self.Theta_0 = np.zeros(T.shape[1])
        ### ****************************  *********************************
        
        #No tiene sentido usar Theta_0
        #Es mejor mu_0
#        self.Theta_0 = np.ones(T.shape[1])
#        self.Theta_0[::2] *= d_s_mu0
#        self.Theta_0[1::2] *= d_d_mu0
#================================ Hay multiplicaciones extrañas
#        self.mu_0 = np.ones(T.shape[1])
#        self.mu_0[::2] *= d_s_mu0
#        self.mu_0[1::2] *= d_d_mu0

        self.mu0 = np.zeros(T.shape[1])
#        self.mu0[::2] = d_s_mu0
#        self.mu0[1::2] = d_d_mu0

        self.prior = prior
        if self.prior:
#            alpha = 1e-2
            self.S_p = self.S0#* alpha
            self.A_p = self.A0
            self.Theta_p = self.mu0 
            return
        
        # =============================================================================
        # Likelihood U|D ~ N(FD, self.S); A = inv(S)
        # =============================================================================
        
        # =============================================================================
        # sig_beta^2 ~ Inv_Gam(v_m/2 , Sm/2)
        # Establishing the hyperparamete sig_beta^2
        # =============================================================================
        #TT = T.T.copy()
        TA  = T.T @ self.A
        TAT = TA @ T #ABC(TT, A, T)
        
        
        # =============================================================================
        # Posterior D ~ N(mu_p, S_p). See page 9 of the paper.
        # =============================================================================
        
        self.A_p = TAT + self.A0/sig2_beta # Posterior precision
        self.S_p = np.linalg.inv(self.A_p) # Posterior Covariance

#        self.Theta_p = self.S_p @ ( (TA @ self.U) + (self.A0 @ self.Theta_0) ) # The second part is when the prior mean is different to 0
        self.Theta_p = self.S_p @ ( (TA @ self.U) + (self.A0 @ self.mu0) ) 

        self.Theta_p_raw = self.Theta_p.copy()
        
        # ===== proyeccion al soporte =====
        d = len(self.Theta_p)
        
        a_s = self.s_supp[0]
        b_s = self.s_supp[1]
        a_d = self.d_supp[0]
        b_d = self.d_supp[1]
        
        a = np.array([a_s, a_d] * (d // 2))
        b = np.array([b_s, b_d] * (d // 2))
        
        # Guardamos ambas versiones
        self.Theta_p_raw = self.Theta_p.copy()
        self.Theta_p_proj = np.clip(self.Theta_p, a, b)
#        print("||TAT||:", np.linalg.norm(TAT))
#        print("||A0||:", np.linalg.norm(self.A0))

#        self.Theta_p=self.Theta_p_proj #Nos quedamos con Theta_p_proj

    def Post(self, la1, la2, sig2_betar=5, prior=False):
        #sig2_betar=0.01
        T = self.Event.T
        self.la1 = la1
        self.la2 = la2
    
        # =============================
        # Prior covariance
        # =============================
        self.S0, self.A0 = Create_S0_A0(
            la1=la1, la2=la2,
            ni=self.Event.Fault.rows(),
            nj=self.Event.Fault.cols(),
            si=self.Event.Fault.sfsize[0],
            sj=self.Event.Fault.sfsize[1],
            W_m=self.Event.Fault.WeightMat(),
            beta1=self.beta[0], beta2=self.beta[1]
        )
    
        # =============================
        # Estimate sig2_beta
        # =============================
        nobs = len(self.U)
        par_pri = alpha_beta(self.A0, T, self.U, nobs)
        TS_0T = T @ self.S0 @ T.T
    
        x01 = np.array([par_pri[1] / (par_pri[0] + 1)])
        res = minimize(obj_fun_sig, x01,
                       args=(TS_0T, par_pri, self.Sigma, self.U),
                       bounds=[(1e-12, 1)]) #Era (1e-12, 1)
    
        if sig2_betar is None:
            sig2_beta = res.x[0]
        else:
            sig2_beta = sig2_betar
    
        print("Sigma^2_beta =", sig2_beta)
    
        
        # =============================
        # Prior mean correction
        # =============================
        # We choose the location parameter of the
        # truncated normal so that E[D]=0

        self.mu0 = np.zeros(T.shape[1])
        
#        d_s_mu0, _ = GetMuSig(
#            a=self.s_supp[0],
#            b=self.s_supp[1],
#            mn=0.0
#        )
        
#        d_d_mu0, _ = GetMuSig(
 #           a=self.d_supp[0],
 #           b=self.d_supp[1],
 #           mn=0.0
 #       )
        
 #       d = T.shape[1]
        
  #      self.mu0 = np.array(
   #         [d_s_mu0, d_d_mu0] * (d // 2)
    #    )

        self.prior = prior
    
        if self.prior:
            self.S_p = self.S0
            self.A_p = self.A0
            self.Theta_p = self.mu0.copy()
            return
 #       if self.prior:
        
 #           self.S_p = self.S0
 #           self.A_p = self.A0
        
            # location parameter of the prior MTN
        
 #           self.Theta_p = self.mu0.copy()
#            self.Theta_p_raw = self.Theta_p.copy()        
#            return
        
        # =============================
        # Likelihood terms
        # =============================
        TA = T.T @ self.A
        TAT = TA @ T
    
        # =============================
        # Posterior
        # =============================
        self.A_p = TAT + self.A0 / sig2_beta
        self.S_p = np.linalg.inv(self.A_p)
    
        self.Theta_p = self.S_p @ (TA @ self.U + (self.A0 @ self.mu0) / sig2_beta)
    
        # =============================
        # Save raw solution
        # =============================
        self.Theta_p_raw = self.Theta_p.copy()
    
        # =============================
        # Projection to support
        # =============================
        d = len(self.Theta_p)
    
        a_s, b_s = self.s_supp
        a_d, b_d = self.d_supp
    
        a = np.array([a_s, a_d] * (d // 2))
        b = np.array([b_s, b_d] * (d // 2))
    
        self.Theta_p_proj = np.clip(self.Theta_p, a, b)
        print("||TAT||:", np.linalg.norm(TAT))
        print("||A0||:", np.linalg.norm(self.A0))

    def DIC(self,data):
        """Computes DIC (Deviance Information Criterion) of posterior simulated data
        ----------
        data: numpy.array
           Posterior simulated data
        ----------
        Deviance information criterion as described in Spiegelhalter et al. (2002, p. 587)."""
        theta_mean = data.mean(axis = 0)  #Posterior mean
        log_vero = np.apply_along_axis( self.loglikelihood, 1, data)
        DIC_all = - 2 * log_vero          # D(theta_vector)
        DIC_mean = - 2 * self.loglikelihood(theta_mean) # D(theta_mean)
        mean_DIC =  DIC_all.mean(axis = 0)    # mean(D(theta_vector))
        DIC_i = 2 * mean_DIC - DIC_mean
        return DIC_i
        
    def Theta_Quality(self):
        """
        Evaluate how much the Gaussian posterior mean (before truncation)
        violates the support.
        """
    
        if not hasattr(self, "Theta_p_raw"):
            raise ValueError("Theta_p_raw not found. Run Post() first.")
    
        theta = self.Theta_p_raw
        d = len(theta)
    
        # Support
        a_s, b_s = self.s_supp
        a_d, b_d = self.d_supp
    
        a = np.array([a_s, a_d] * (d // 2))
        b = np.array([b_s, b_d] * (d // 2))
   # 
    #    # Counts
        left = np.sum(theta < a)
        right = np.sum(theta > b)
        inside = np.sum((theta >= a) & (theta <= b))
    
        # Strike / Dip
        theta_s = theta[::2]
        theta_d = theta[1::2]
    
        a_s_vec = a[::2]
        b_s_vec = b[::2]
        a_d_vec = a[1::2]
        b_d_vec = b[1::2]
    
        strike_left = np.sum(theta_s < a_s_vec)
        strike_right = np.sum(theta_s > b_s_vec)
    
        dip_left = np.sum(theta_d < a_d_vec)
        dip_right = np.sum(theta_d > b_d_vec)
   # 
        n = len(theta)
    
        print("\n---- Theta_p (RAW) Quality Report ----")
        print("Total parameters:", n)
    
        print("\nOverall")
        print("Inside support:", inside, f"({inside/n*100:.2f}%)")
        print("Left violations:", left, f"({left/n*100:.2f}%)")
        print("Right violations:", right, f"({right/n*100:.2f}%)")
    
        print("\nStrike")
        print("Left:", strike_left, "Right:", strike_right)
    
        print("\nDip")
        print("Left:", dip_left, "Right:", dip_right)
    
        return {
            "inside": inside,
            "left": left,
            "right": right,
            "strike_left": strike_left,
            "strike_right": strike_right,
            "dip_left": dip_left,
            "dip_right": dip_right
        }

        
    def Run_MCMC(self, itera = 1, n = 100_000, ss = 2000, BurnIn = 60000, 
                 d_d_init=0.05, saveoutput = True, saveconfig=True, init='MAP'): 
        """
        Simulate from the truncated normal calculating the DIC
        Parameters
        ----------
        la1 : float
            Correlation length for the strike component.
        la2 : float
            Correlation length for the dip component.
        itera : int
            Number of the iteration.
        n: int
            number of simulations: length of the chain without Burn-in
        ss: int        config=dict( n=n, itera=itera, ss=ss, BurnIn=BurnIn, saveoutput=saveoutput)

            Sample size; number of simulations to save.
            
        d_d_init: initial values for dip displacements, strike displacemntes are initiated with 0
            
        saveoutput : bolean
            If saveoutput = True, save the simulations else only return the simulations
            simu and the log ene        path_la_sali = path_la + "output/"  # Path to save the initial state for future simulations logEnergy. 
            The default is True.
                    config=dict( n=n, itera=itera, ss=ss, BurnIn=BurnIn, saveoutput=saveoutput)

        saveconfig : bolean
            If saveconfig = True, save the MCMC config in a file else the MCMC config is not
            saved. The default is True.
            
        init: character
            Is the initial point of the HODG, 'MAP', 'zero' or 'random'

        Returns
        -------
        Save la1, la2, and the DIC in the DIC.txt file.

        """
        
        # path to save the simulations 
        path_la = self.output_dir + "Sim_la1_%s_la2_%s/" % (self.la1, self.la2) # Path to save the mean and covariance

        
        # Create target Directory if don't exist
        makedir(path_la)        

        
        
        d = len(self.Theta_p)
        # We restrict the support a_s < d_s < b_s and a_d < d_d < b_s
        a_s = self.s_supp[0] 
        b_s = self.s_supp[1]
        a_d = self.d_supp[0] 
        b_d = self.d_supp[1]

        a = np.array([a_s, a_d] * (d // 2))
        b = np.array([b_s, b_d] * (d // 2))


        m = BurnIn + n # Number of simulations
        # =============================================================================
        #     Initial state value for the MCMC simulations
        # =============================================================================
        
        #x0 = np.zeros(len(self.Theta_p)) #Modified March 10/2026
        #x0[1::2] = d_d_init # Can be changed for another small value #Modified March-10 /2026
        
        # Initial state for the MCMC simulations
        if init == "MAP":
            # Initial state: MAP of the Gaussian posterior
#            x0 = self.Theta_p.copy()
            # enforce truncation support
#            x0 = np.minimum(np.maximum(x0, a), b) #Add Rodrigo GS        
#            x0 = np.minimum(np.maximum(self.Theta_p, a), b)

#New for the bassi_Oax            
            eps = 1e-8
            x0 = np.minimum(np.maximum(self.Theta_p, a + eps), b - eps)

        elif init == "zero":
            x0 = np.zeros(len(self.Theta_p))
            x0[1::2] = d_d_init
#=========================================0
#        print("min x0-a:", np.min(x0-a)) #Borrar
#        print("min b-x0:", np.min(b-x0)) #Borrar
        
        #proyectar al soporte
        #x0 = np.clip(x0, a, b) #add april 15/26
#        print("mean(mu ds) =", np.mean(self.Theta_p[0::2]))
#        print("mean(mu dd) =", np.mean(self.Theta_p[1::2]))
        
#        print("mean(x0 ds) =", np.mean(x0[0::2]))
#        print("mean(x0 dd) =", np.mean(x0[1::2]))
#        self.Sdiag=Sdiag = np.diag(np.diag(self.S0))
        self.simu, self.logpost = \
                        HODG_sampler(m=m, a = a, b = b, x0 = x0, mu = self.Theta_p, 
                            BurnIn = BurnIn, sigma = self.S_p, A = self.A_p,
                            saveoutput = saveoutput, 
                            nsave=m//ss, itera=itera, 
                            path = path_la)

        if not(self.prior):
            # Save the DIC
            x = np.array([self.la1, self.la2, self.DIC(self.simu)]) 
            outname_DIC = self.output_dir + "DIC.txt"
            with open(outname_DIC, 'a') as outfile:
                np.savetxt(outfile, x.reshape((1,len(x))), 
                            fmt=['%-3.0f','%-3.0f','%-7.12f'])
            outfile.close()
        
        if saveconfig:
            config = dict(prior=self.prior, n=n, itera=itera, ss=ss, BurnIn=BurnIn, saveoutput=saveoutput)
            dump( config, open( path_la + "config.json", "w"))
        return self.simu, self.logpost #Modified Rodrigo GS
         


    def PlotResults_old(self,estimator="map_mcmc"): #Rodrigo Add estimator
        """Post treatment of samples and plotting, 
           simu already has the burn_in and subsampling.
        """
        
        ### Reshape the ODG as a 3D tensor
        T = self.simu.shape[0]
        nx, ny = self.Fault.shape
        self.simu_ts = self.simu.view().reshape(( T, nx*ny, 2))
        ### simu_ts[i] nx*ny, 2 with the d_s and d_d movements of the i-th simulation
        
        ### Calculate the norms of the displacemnets
        self.norm_displ = np.linalg.norm( self.simu_ts, axis=2) # shape (T, nx*ny)
        ### The median of the norm of the displacements, as point estimator
        self.median_norm_displ = np.median(self.norm_displ, axis=0) 
        
        ### ===== ESTIMATOR BLOCK =====

        if estimator == "map_mcmc":

            # idx max posterior
            idx_map = np.argmax(self.logpost)

            # complete parameter vector
            self.theta_est = self.simu[idx_map, :]

            # reshape to (subfaults, 2)
            theta_map_rs = self.theta_est.reshape((nx*ny, 2))

            # norm slip
            self.estimator_norm = np.linalg.norm(
                                        theta_map_rs,
                                        axis=1
                                   )

        elif estimator == "median":

            # median of each component
            self.theta_est = np.median(self.simu, axis=0)

            theta_med_rs = self.theta_est.reshape((nx*ny, 2))

            self.estimator_norm = np.linalg.norm(
                                        theta_med_rs,
                                        axis=1
                                   )

        else:

            raise ValueError(
                "estimator could be 'map_mcmc' or 'median'"
            )

        ### =========================================

        
        #mean_norm_displ = np.mean(norm_displ, axis=0)
        
        ### NOTE: Francisco used to do it wrong, he first calculated the median
        ### of each displacement and the plotted its norm
        
        
        ### The coeficient of variation of the norms of the displacements
        self.CV = np.sqrt(np.var( self.norm_displ, axis=0))/(np.mean( self.norm_displ, axis=0) + 1e-6)
        
        ### Plot it
        fig1, ax = subplots( nrows=2, ncols=2, figsize=( 14, 7))
        self.PlotLogpost(ax=ax[0,0])
        self.PlotMw(ax=ax[0,1])
 #       self.Fault.Plot_Data( self.median_norm_displ, legend_label="Slip Magnitude (m)", ax=ax[1,1])#Aqui hay que añadir
 #       self.Fault.Plot_Data(   self.CV, legend_label="CV", ax=ax[1,0])
        
        self.Fault.Plot_Data(self.estimator_norm,legend_label="Slip Magnitude (MAP-MCMC)" 
            if estimator=="map_mcmc" else "Slip Magnitude",ax=ax[1,1]        )

        self.Fault.Plot_Data(self.CV,legend_label="CV",ax=ax[1,0])
        return ax

    def PlotResults(self, estimator="map_mcmc"):
        """
        Post treatment of samples and plotting.
        simu already has burn-in and thinning applied.
        """
    
        import geopandas as gpd
    
        # ==========================================================
        # RESHAPE MCMC SAMPLES
        # ==========================================================
    
        T = self.simu.shape[0]
    
        nx, ny = self.Fault.shape
    
        self.simu_ts = self.simu.reshape((T, nx*ny, 2))
    
        # ==========================================================
        # SLIP NORMS
        # ==========================================================
    
        self.norm_displ = np.linalg.norm(
            self.simu_ts,
            axis=2
        )
    
        self.median_norm_displ = np.median(
            self.norm_displ,
            axis=0
        )
    
        # ==========================================================
        # ESTIMATOR
        # ==========================================================
    
        if estimator == "map_mcmc":
    
            idx_map = np.argmax(self.logpost)
    
            self.theta_est = self.simu[idx_map, :]
    
        elif estimator == "median":
    
            self.theta_est = np.median(
                self.simu,
                axis=0
            )
   
        elif estimator == "true_map":

                self.theta_est = self.Theta_p_proj
    
        else:
    
            raise ValueError(
                "estimator must be 'map_mcmc' or 'median'"
            )
    
        # reshape estimator
    
        theta_rs = self.theta_est.reshape((nx*ny, 2))
    
        # slip magnitude
    
        self.estimator_norm = np.linalg.norm(
            theta_rs,
            axis=1
        )
    
        # ==========================================================
        # COEFFICIENT OF VARIATION
        # ==========================================================
    
        self.CV = (
            np.sqrt(np.var(self.norm_displ, axis=0))
            /
            (np.mean(self.norm_displ, axis=0) + 1e-6)
        )
    
        # ==========================================================
        # FIGURE
        # ==========================================================
    
        fig1, ax = subplots(
            nrows=2,
            ncols=2,
            figsize=(14, 7)
        )
    
        # ----------------------------------------------------------
    
        self.PlotLogpost(ax=ax[0,0])
    
        self.PlotMw(ax=ax[0,1])
    
        # ==========================================================
        # SLIP MAP
        # ==========================================================
    
        self.Fault.Plot_Data(
            self.estimator_norm,
            legend_label=(
                "Slip Magnitude (m)"
                if estimator == "map_mcmc"
                else "Slip Magnitude"
            ),
            ax=ax[1,1]
        )
    
        # ==========================================================
        # CV MAP
        # ==========================================================
    
        self.Fault.Plot_Data(
            self.CV,
            legend_label="CV",
            ax=ax[1,0]
        )
                
        # ==========================================================
        # GPS STATIONS
        # ==========================================================
    
        stats = self.Event.stats_df(
            stats_name="selected_GPS_stats.dat"
        )
    
        gdf = gpd.GeoDataFrame(
            stats,
            geometry=gpd.points_from_xy(
                stats["x"],
                stats["y"]
            ),
            crs="epsg:6369"
        )
    
        # stations
    
        gdf.plot(
            ax=ax[1,1],
            color="greenyellow",
            marker="^",
            edgecolor="black",
            markersize=80,
            zorder=10
        )
    
        # ==========================================================
        # PREDICTED GPS
        # ==========================================================
    
        Upred = self.Event.T @ self.theta_est
    
        # ==========================================================
        # OBSERVED ARROWS
        # ==========================================================
    
        self.AddArrows(
            statsgdf=gdf,
            displacements=self.Event.U,
            rotang=self.Fault.rot_ang,
            ax=ax[1,1],
            nsli=gdf.shape[0],
            crs="epsg:6369",
            colorH="red",
            colorV="blue",
            inverted=False,
            vecScale=2000
        )
    
        # ==========================================================
        # PREDICTED ARROWS
        # ==========================================================
    
        self.AddArrows(
            statsgdf=gdf,
            displacements=Upred,
            rotang=self.Fault.rot_ang,
            ax=ax[1,1],
            nsli=gdf.shape[0],
            crs="epsg:6369",
            colorH="green",
            colorV="green",
            inverted=True,
            vecScale=2000
        )
    
        return ax
    
    def PlotLogpost_aux( self, ax=None):
        if ax is None:
            fig, ax = subplots()
        ax.plot( self.logpost, '-')
        ax.set_xlabel("Iteration")
        ax.set_ylabel("LogPost")
    
    def PlotLogpost(self, ax=None, smooth=True, window=500):

        import numpy as np
        import matplotlib.pyplot as plt
    
        if ax is None:
    
            fig, ax = plt.subplots(
                figsize=(8,4)
            )
    
        # ==========================================================
        # ITERATIONS
        # ==========================================================
    
        iterations = np.arange(len(self.logpost))
    
        # ==========================================================
        # RAW TRACE
        # ==========================================================
    
        ax.plot(
            iterations,
            self.logpost,
    
            color="blue",
    
#            alpha=0.4,
    
            linewidth=0.7,
    
    #        label="Log-posterior"
        )
    
    
        # ==========================================================
        # LABELS
        # ==========================================================
    
        ax.set_xlabel(
            "Iteration"
        )
    
        ax.set_ylabel(
            "Log-posterior"
        )
    
        ax.set_title(
            "Trace of the log-posterior"
        )
    
        ax.legend()
    
        ax.grid(
            alpha=0.3
        )
    
        return ax

    def PlotMw( self, threshold=0.005, ax=None):
        if ax is None:
            fig, ax = subplots()       
        self.sample_Mw = Mw( self.norm_displ, A=self.Fault.row_width*1e3 * self.Fault.col_width*1e3, threshold=threshold)
        ax.hist( self.sample_Mw )
        sample_Mw = Mw( self.norm_displ, A=self.Fault.row_width*1e3 * self.Fault.col_width*1e3, threshold=0.00)
        ax.hist(sample_Mw, histtype='step', lw=4)
        ax.set_xlabel(r"$M_w$ Nm")
        
    def AddArrows_old( self, statsgdf, displacements, rotang, ax, nsli=15, crs="epsg:6369", vecScale=1800000,
                  colorH="green", colorV="green", inverted=True):
       """Crs refers to coordinate reference system of the displacements. statsgdf must have 
       valid crs."""
       displacements=np.reshape(displacements,(nsli,3))
       R= np.array([[np.cos(np.radians(rotang)),np.sin(np.radians(rotang)),  0],
                      [-np.sin(np.radians(rotang)),np.cos(np.radians(rotang)),  0],
                      [0, 0, 1,]])
       displacements=displacements@R
       statsgdf = statsgdf.to_crs(crs)
       statsgdf_traslad = statsgdf.copy()
       statsgdf_vertical = statsgdf.copy()
       for cont,geom in enumerate(statsgdf_traslad.geometry):
           x=geom.x+vecScale*displacements[cont,0]
           y=geom.y+vecScale*displacements[cont,1]
           v=geom.y-vecScale*displacements[cont,2] 
           geo=gpd.points_from_xy(x=[x], y=[y])
           geoV=gpd.points_from_xy(x=[geom.x], y=[v])
           statsgdf_traslad.loc[cont, "geometry"] = geo[0]
           statsgdf_vertical.loc[cont, "geometry"] = geoV[0]       
       statsgdf=statsgdf.to_crs("epsg:6369") #4326
       statsgdf_traslad=statsgdf_traslad.to_crs("epsg:6369")
       statsgdf_vertical=statsgdf_vertical.to_crs("epsg:6369")
       linestyle="-"
       if inverted:
           linestyle=(0,(3,9))
       for cont in range(0,statsgdf.shape[0]):
           ax.annotate("",
                       xytext=(statsgdf.geometry[cont].x, statsgdf.geometry[cont].y), xycoords='data',
                       xy=(statsgdf_traslad.geometry[cont].x, statsgdf_traslad.geometry[cont].y),
                       textcoords='data',arrowprops=dict(width=0.3,color=colorH,headwidth=10,
                                                         headlength=8,linestyle=linestyle,
                                                         linewidth=1,
                                       connectionstyle="arc3",zorder=20),
                       )
           ax.annotate("",
                       xytext=(statsgdf.geometry[cont].x, statsgdf.geometry[cont].y), xycoords='data',
                       xy=(statsgdf_vertical.geometry[cont].x, statsgdf_vertical.geometry[cont].y),
                       textcoords='data',arrowprops=dict(width=0.3,color=colorV,headwidth=10,
                                                         headlength=8,linestyle=linestyle,
                                                         linewidth=1,
                                       connectionstyle="arc3",zorder=20),
                       )
    def AddArrows(
        self,
        statsgdf,
        displacements,
        rotang,
        ax,
        nsli=15,
        crs="epsg:6369",
        vecScale=2000,
        colorH="green",
        colorV="green",
        inverted=True):

        """
        Draw horizontal and vertical GPS displacement arrows.
        """
    
        import numpy as np
        import geopandas as gpd
    
        # ==========================================================
        # RESHAPE DISPLACEMENTS
        # ==========================================================
    
        displacements = np.reshape(displacements, (nsli, 3))
    
        # ==========================================================
        # ROTATION MATRIX
        # ==========================================================
    
        R = np.array([
            [ np.cos(np.radians(rotang)),
              np.sin(np.radians(rotang)),
              0 ],
    
            [ -np.sin(np.radians(rotang)),
               np.cos(np.radians(rotang)),
               0 ],
    
            [ 0, 0, 1 ]
        ])
    
        displacements = displacements @ R
    
        # ==========================================================
        # COPY GEODATAFRAMES
        # ==========================================================
    
        statsgdf_traslad = statsgdf.copy()
    
        statsgdf_vertical = statsgdf.copy()
    
        # ==========================================================
        # CREATE DISPLACED POINTS
        # ==========================================================
    
        for cont, geom in enumerate(statsgdf.geometry):
    
            # ------------------------------------------
            # original coordinates
            # ------------------------------------------
    
            x0 = geom.x
    
            y0 = geom.y
    
            # ------------------------------------------
            # displaced coordinates
            # ------------------------------------------
    
            x1 = x0 + vecScale * displacements[cont,0]
    
            y1 = y0 + vecScale * displacements[cont,1]
    
            yv = y0 - vecScale * displacements[cont,2]
    
            # ------------------------------------------
            # assign new geometry
            # ------------------------------------------
    
            statsgdf_traslad.loc[cont, "geometry"] = (
                gpd.points_from_xy([x1], [y1])[0]
            )
    
            statsgdf_vertical.loc[cont, "geometry"] = (
                gpd.points_from_xy([x0], [yv])[0]
            )
    
        # ==========================================================
        # LINESTYLE
        # ==========================================================
    
        linestyle = "-"
    
        if inverted:
    
            linestyle = (0, (3, 9))
    
        # ==========================================================
        # DRAW ARROWS
        # ==========================================================
    
        for cont in range(statsgdf.shape[0]):
    
            # ------------------------------------------
            # HORIZONTAL
            # ------------------------------------------
    
            ax.annotate(
                "",
    
                xy=(
                    statsgdf_traslad.geometry.iloc[cont].x,
                    statsgdf_traslad.geometry.iloc[cont].y
                ),
    
                xytext=(
                    statsgdf.geometry.iloc[cont].x,
                    statsgdf.geometry.iloc[cont].y
                ),
    
                arrowprops=dict(
                    color=colorH,
                    linewidth=1.5,
                    headwidth=8,
                    headlength=8,
                    linestyle=linestyle
                ),
    
                zorder=20
            )
    
            # ------------------------------------------
            # VERTICAL
            # ------------------------------------------
    
            ax.annotate(
                "",
    
                xy=(
                    statsgdf_vertical.geometry.iloc[cont].x,
                    statsgdf_vertical.geometry.iloc[cont].y
                ),
    
                xytext=(
                    statsgdf.geometry.iloc[cont].x,
                    statsgdf.geometry.iloc[cont].y
                ),
    
                arrowprops=dict(
                    color=colorV,
                    linewidth=1.5,
                    headwidth=8,
                    headlength=8,
                    linestyle=linestyle
                ),
    
                zorder=20
            )

    def AddGPSStations(self, ax, mode="guerrero"):

        import geopandas as gpd
    
        stats = self.Event.stats_df(
            stats_name="selected_GPS_stats.dat"
        )
    
        # ==========================================================
        # GUERRERO
        # ==========================================================
    
        if mode.lower() == "guerrero":
    
            lon = stats["y"] - 360
            lat = stats["x"]
    
        # ==========================================================
        # OAXACA
        # ==========================================================
    
        elif mode.lower() == "oaxaca":
    
            lon = stats["x"]
            lat = stats["y"]
    
        else:
    
            raise ValueError(
                "mode must be 'guerrero' or 'oaxaca'"
            )
    
        gdf = gpd.GeoDataFrame(
            stats,
            geometry=gpd.points_from_xy(
                lon,
                lat
            ),
            crs="epsg:4326"
        )
    
        ax.scatter(
            gdf.geometry.x,
            gdf.geometry.y,
            marker="^",
            s=80,
            c="lime",
            edgecolors="black",
            zorder=20,
            label="GPS Stations"
        )
    
        return gdf
    
    def PlotSlipMapGPS(self, estimator="map_mcmc"):

        """
        Plot slip map together with GPS stations
        and observed/predicted displacements.
        """
    
        import numpy as np
        import matplotlib.pyplot as plt
        import geopandas as gpd
    
        # ==========================================================
        # ESTIMATOR
        # ==========================================================
    
        nx, ny = self.Fault.shape
    
        if estimator == "map_mcmc":
    
            idx_map = np.argmax(self.logpost)
    
            theta_est = self.simu[idx_map, :]
    
        elif estimator == "median":
    
            theta_est = np.median(
                self.simu,
                axis=0
            )
        
        elif estimator == "true_map":

                theta_est = self.Theta_p_proj        

        else:
    
            raise ValueError(
                "estimator must be 'map_mcmc' or 'median'"
            )
    
        # ==========================================================
        # SLIP MAGNITUDE
        # ==========================================================
    
        theta_rs = theta_est.reshape((nx*ny, 2))
    
        slip_norm = np.linalg.norm(
            theta_rs,
            axis=1
        )
    
        # ==========================================================
        # FIGURE
        # ==========================================================
    
        fig, ax = plt.subplots(
            figsize=(10,8)
        )
    
        # ==========================================================
        # SLIP MAP
        # ==========================================================
    
        self.Fault.Plot_Data(
            slip_norm,
            legend_label="Slip Magnitude (m)",
            ax=ax
        )
    
        print(ax.get_xlim())
        print(ax.get_ylim())
            
        # ==========================================================
        # GPS DATAFRAME
        # ==========================================================
    
        stats = self.Event.stats_df(
            stats_name="selected_GPS_stats.dat"
        )
        
        lon = stats["y"] - 360
        
        lat = stats["x"]
        
        gdf = gpd.GeoDataFrame(
            stats,
            geometry=gpd.points_from_xy(
                x=lon,
                y=lat
            ),
            crs="epsg:4326"
        )        
        # convert ONLY for plotting
    
#        gdf = gdf.to_crs("epsg:4326")
        
        print("GPS coordinates:")

        print(
            gdf.geometry.x.min(),
            gdf.geometry.x.max()
        )
        
        print(
            gdf.geometry.y.min(),
            gdf.geometry.y.max()
        )
    
        # ==========================================================
        # GPS STATIONS
        # ==========================================================
    
        ax.scatter(
            gdf.geometry.x,
            gdf.geometry.y,
    
            marker="^",
    
            s=80,
    
            c="lime",
    
            edgecolors="black",
    
            zorder=10,
    
            label="GPS Stations"
        )
    
        # ==========================================================
        # PREDICTED DISPLACEMENTS
        # ==========================================================
    
        Upred = self.Event.T @ theta_est
    
        # ==========================================================
        # RESHAPE
        # ==========================================================
    
        Uobs_rs = np.reshape(
            self.Event.U,
            (gdf.shape[0], 3)
        )
    
        Upred_rs = np.reshape(
            Upred,
            (gdf.shape[0], 3)
        )
        # ==========================================================
        # VERTICAL SIGN CONVENTION
        # ==========================================================
        
        if self.Event.Z_positive == False:
        
            Uobs_rs[:,2] *= -1
        
            Upred_rs[:,2] *= -1
    
        # ==========================================================
        # OBSERVED GPS
        # ==========================================================
    
        ax.quiver(
    
            gdf.geometry.x,
            gdf.geometry.y,
    
            Uobs_rs[:,0],
            Uobs_rs[:,1],
    
            color="red",
    
            scale=0.3,
    
            width=0.003,
    
            zorder=20,
    
            label="Horizontal (Observed)"
        )
    
        # ==========================================================
        # PREDICTED GPS
        # ==========================================================
    
        ax.quiver(
    
            gdf.geometry.x,
            gdf.geometry.y,
    
            Upred_rs[:,0],
            Upred_rs[:,1],
    
            color="green",
    
            scale=0.3,
            
#            alpha=0.5,
    
            width=0.003,
    
            zorder=20,
    
            label="Horizontal (Inverted)"
        )
        
        # ==========================================================
        # OBSERVED VERTICAL
        # ==========================================================
        
        ax.quiver(
        
            gdf.geometry.x,
            gdf.geometry.y,
        
            np.zeros_like(Uobs_rs[:,2]),
            Uobs_rs[:,2],
        
            color="blue",
        
            scale=0.3,
        
            width=0.003,
        
            zorder=20,
        
            label="Vertical (Observed)"
        )
        
        # ==========================================================
        # PREDICTED VERTICAL
        # ==========================================================
        
        ax.quiver(
        
            gdf.geometry.x,
            gdf.geometry.y,
        
            np.zeros_like(Upred_rs[:,2]),
            Upred_rs[:,2],
        
            color="black",
            
            alpha=0.5,
            
#            scale=0.3,
        
            width=0.003,
        
            zorder=20,
        
            label=" Vertical (Inverted)"
        )
        
        # ==========================================================
        # TITLE
        # ==========================================================
    
        ax.set_title(
            "Slip inversion with GPS displacements"
        )
    
        ax.legend()
    
        plt.show()
    
        return fig, ax
        
    def PlotSlipMapGPS_Oax(self, estimator="map_mcmc",scale_user=0.08, scale_user_h=0.04):

        """
        Plot slip map together with GPS stations
        and observed/predicted displacements.
        """
    
        import numpy as np
        import matplotlib.pyplot as plt
        import geopandas as gpd
    
        # ==========================================================
        # ESTIMATOR
        # ==========================================================
    
        nx, ny = self.Fault.shape
    
        if estimator == "map_mcmc":
    
            idx_map = np.argmax(self.logpost)
    
            theta_est = self.simu[idx_map, :]
    
        elif estimator == "median":
    
            theta_est = np.median(
                self.simu,
                axis=0
            )
        
        elif estimator == "true_map":

                theta_est = self.Theta_p_proj        

        else:
    
            raise ValueError(
                "estimator must be 'map_mcmc' or 'median'"
            )
    
        # ==========================================================
        # SLIP MAGNITUDE
        # ==========================================================
    
        theta_rs = theta_est.reshape((nx*ny, 2))
    
        slip_norm = np.linalg.norm(
            theta_rs,
            axis=1
        )
        
    
        # ==========================================================
        # FIGURE
        # ==========================================================
    
        fig, ax = plt.subplots(
            figsize=(10,8)
        )
    
        # ==========================================================
        # SLIP MAP
        # ==========================================================
    
        self.Fault.Plot_Data(
            slip_norm,
            legend_label="Slip Magnitude (m)",
            ax=ax
        )
    
        print(ax.get_xlim())
        print(ax.get_ylim())
            
        # ==========================================================
        # GPS DATAFRAME
        # ==========================================================
    
        stats = self.Event.stats_df(
            stats_name="selected_GPS_stats.dat"
        )
        
        gdf = gpd.GeoDataFrame(
            stats,
            geometry=gpd.points_from_xy(
                x=stats["x"],   # longitude
                y=stats["y"]    # latitude
            ),
            crs="epsg:4326"
        )   
        # convert ONLY for plotting
    
#        gdf = gdf.to_crs("epsg:4326")
        
        print("GPS coordinates:")

        print(
            gdf.geometry.x.min(),
            gdf.geometry.x.max()
        )
        
        print(
            gdf.geometry.y.min(),
            gdf.geometry.y.max()
        )
    
        # ==========================================================
        # GPS STATIONS
        # ==========================================================
    
        ax.scatter(
            gdf.geometry.x,
            gdf.geometry.y,
    
            marker="^",
    
            s=80,
    
            c="lime",
    
            edgecolors="black",
    
            zorder=10,
    
            label="GPS Stations"
        )
    
        # ==========================================================
        # PREDICTED DISPLACEMENTS
        # ==========================================================
    
        Upred = self.Event.T @ theta_est
    
        # ==========================================================
        # RESHAPE
        # ==========================================================
    
        Uobs_rs = np.reshape(
            self.Event.U,
            (gdf.shape[0], 3)
        )
    
        Upred_rs = np.reshape(
            Upred,
            (gdf.shape[0], 3)
        )
        # ==========================================================
        # VERTICAL SIGN CONVENTION
        # ==========================================================
        
#        if self.Event.Z_positive == False:
        
#            Uobs_rs[:,2] *= -1
        
#            Upred_rs[:,2] *= -1
    
    
        # ==========================================================
        # OBSERVED GPS
        # ==========================================================
    
        ax.quiver(
    
            gdf.geometry.x,
            gdf.geometry.y,
    
            Uobs_rs[:,0],
            Uobs_rs[:,1],
    
            color="red",
    
            scale=scale_user_h, #0.04
    
            width=0.003,
    
            zorder=20,
    
            label="Horizontal (Observed)"
        )
    
        # ==========================================================
        # PREDICTED GPS
        # ==========================================================
    
        ax.quiver(
    
            gdf.geometry.x,
            gdf.geometry.y,
    
            Upred_rs[:,0],
            Upred_rs[:,1],
    
            color="green",
    
            scale=scale_user_h, #2*10**(-9), #En Oaxaca funciona 0.04
            
#            alpha=0.5,
    
            width=0.003,
    
            zorder=20,
    
            label="Horizontal (Inverted)"
        )
        
        # ==========================================================
        # OBSERVED VERTICAL
        # ==========================================================
        
        ax.quiver(
        
            gdf.geometry.x,
            gdf.geometry.y,
        
            np.zeros_like(Uobs_rs[:,2]),
            Uobs_rs[:,2],
        
            color="blue",
        
            scale=scale_user,
        
            width=0.003,
        
            zorder=20,
        
            label="Vertical (Observed)"
        )
        
        # ==========================================================
        # PREDICTED VERTICAL
        # ==========================================================
        
        ax.quiver(
        
            gdf.geometry.x,
            gdf.geometry.y,
        
            np.zeros_like(Upred_rs[:,2]),
            Upred_rs[:,2],
        
            color="black",
            
#            alpha=0.5,
            
            scale=scale_user, #1*10**(-9), #funciona 0.08
        
            width=0.003,
        
            zorder=20,
        
            label=" Vertical (Inverted)"
        )
        
        # ==========================================================
        # TITLE
        # ==========================================================
    
        ax.set_title(
            "Slip inversion with GPS displacements"
        )
    
        ax.legend()
    
        plt.show()
    
        return fig, ax
    def PlotCV(self,gps_mode="oaxaca",delta=0.00):

        import numpy as np
        import matplotlib.pyplot as plt
        import geopandas as gpd
        
        # ==========================================================
        # CV
        # ==========================================================
    
        self.CV = (
            np.sqrt(np.var(self.norm_displ, axis=0))
            /
            (np.mean(self.norm_displ, axis=0) + delta) #Estaba en 1e-6, 0.09
        )
    
        fig, ax = plt.subplots(
            figsize=(10,8)
        )
    
        self.Fault.Plot_Data(
            self.CV,
            legend_label="CV",
            ax=ax
        )
    
        # ==========================================================
        # GPS STATIONS
        # ==========================================================
    
        self.AddGPSStations(
            ax,
            mode=gps_mode
        )
        return fig, ax

    def PlotMwPosterior(self, estimator="map_mcmc", threshold=0.00,mu=32e9):

        """
        Plot the posterior distribution of Mw obtained by
        transforming every posterior slip sample.
        
        The vertical lines correspond to the Mw computed from
        the posterior median slip field and from the selected
        point estimator (MAP or posterior median).
        """    
        import numpy as np
        import matplotlib.pyplot as plt
    
        # ==========================================================
        # RESHAPE SAMPLES
        # ==========================================================
    
        T = self.simu.shape[0]
    
        nx, ny = self.Fault.shape
    
        simu_ts = self.simu.reshape((T, nx*ny, 2))
    
        # ==========================================================
        # SLIP NORMS
        # ==========================================================
    
        norm_displ = np.linalg.norm(
            simu_ts,
            axis=2
        )
    
        # ==========================================================
        # SUBFAULT AREA
        # ==========================================================
    
        A = (
            self.Fault.row_width * 1e3
            *
            self.Fault.col_width * 1e3
        )
    
        # ==========================================================
        # POSTERIOR Mw SAMPLES
        # ==========================================================
    
        sample_Mw = Mw(
            norm_displ,
            A=A,
            threshold=threshold,
            mu=mu
        )
        
        # ==========================================================
        # REMOVE NON-FINITE VALUES
        # ==========================================================
        
        sample_Mw = sample_Mw[
            np.isfinite(sample_Mw)
        ]
        
        # ==========================================================
        # POSTERIOR Mw MEDIAN
        # ==========================================================
        
        Mw_post_median = np.median(sample_Mw)
    
        # ==========================================================
        # Mw FROM POSTERIOR MEDIAN SLIP ESTIMATOR
        # ==========================================================
        
        theta_median = np.median(
            self.simu,
            axis=0
        )
        
        theta_median = theta_median.reshape((nx*ny, 2))
        
        median_norm = np.linalg.norm(
            theta_median,
            axis=1
        )
        
        Mw_median = Mw(
            median_norm.reshape(1,-1),
            A=A,
            threshold=threshold,
            mu=mu
        )[0]    
        # ==========================================================
        # PARAMETER ESTIMATOR
        # ==========================================================
    
        if estimator == "map_mcmc":
    
            idx_map = np.argmax(self.logpost)
    
            theta_est = self.simu[idx_map, :]
    
            estimator_label = "MAP"
    
        elif estimator == "median":
    
            theta_est = np.median(
                self.simu,
                axis=0
            )
    
            estimator_label = "Median"
        else:
    
            raise ValueError(
                "estimator must be 'map_mcmc' or 'median'"
            )
    
        # ==========================================================
        # ESTIMATOR Mw
        # ==========================================================
    
        theta_rs = theta_est.reshape((nx*ny, 2))
    
        estimator_norm = np.linalg.norm(
            theta_rs,
            axis=1
        )
    
        Mw_estimator = Mw(
            estimator_norm.reshape(1,-1),
            A=A,
            threshold=threshold
        )[0]
    
        # ==========================================================
        # FIGURE
        # ==========================================================
    
        fig, ax = plt.subplots(
            figsize=(8,6)
        )
    
        # ==========================================================
        # HISTOGRAM
        # ==========================================================
    
        ax.hist(
            sample_Mw,
            bins=30,
            density=True,
            alpha=0.6,
            color="lightgray",
            edgecolor="black"
        )
        
#########Posterior median        
#        ax.axvline(
#        Mw_post_median,
#        color="black",
#        lw=3,
#        label=(
#            r"Median($M_w|\mathbf{U}$)"
#            f" = {Mw_post_median:.3f}"
#        )
#    )
        
        # ==========================================================
        # POSTERIOR from  MEDIAN 
        # ==========================================================
    
        ax.axvline(
            Mw_median,
            color="red",
            lw=3,
            label=(
                "Mw(Median)"
                f" = {Mw_median:.3f}"
            )
        )    
        
        # ==========================================================
        # MAP / MEDIAN ESTIMATOR LINE
        # ==========================================================
    
        ax.axvline(
            Mw_estimator,
            color="green",
            lw=3,
            linestyle="--",
            label=(
                f"Mw({estimator_label})"
                f" = {Mw_estimator:.3f}"
            )
        )
    
        # ==========================================================
        # LABELS
        # ==========================================================
    
        ax.set_xlabel(r"$M_w$")
    
        ax.set_ylabel("Density")
    
        ax.set_title(
            r"Posterior distribution of $M_w$"
        )
    
        ax.legend()
    
        plt.show()
        
        theta_mean = np.mean(self.simu, axis=0)

        theta_rs = theta_mean.reshape(-1,2)
        
        norms = np.linalg.norm(theta_rs, axis=1)
        
        print("Mean slip:", np.mean(norms))
        print("Max slip :", np.max(norms))
        print("Total slip sum:", np.sum(norms))
        
        print("Area per subfault (km²):",
              A/1e6)

        print("Number of subfaults:",
        len(norms))
    
        return fig, ax
    """
    def Compute_CV(self,la1,la2):
        ###Computes Coefficient of Variation
        #Parameters
        #----------
        #la1 : float
        #    Correlation length for the strike component.
        #la2 : float
        #    Correlation length for the dip component.
        #
        #Returns
        #-------
        #Saves Coefficient of Variaton and returns it as a numpy.array
        ###
        path = self.Fault.rootdir
        path_Fault = path + self.Event.Fault.name +"/"             # Path with data
        path_Event=path_Fault+self.Event.name +"/"
        path_la = self.output_dir + "Sim_la1_%s_lres = minimize( obj, x0=0.0)a2_%s/" % (la1,la2) # Path to save the mean and covariance
        path_la_sali = path_la + "output/"  # Path to save the initial state for future simulations
        
        with open(path_la_sali+'config.txt') as f:
            dictoniary = f.read()
        config = ast.literal_eval(dictoniary)
        m= config["BurnIn"] + config["n"]
        itera=config["itera"]
        data1 = np.loadtxt(path_la_sali+"sim%sm%s.txt" % (itera, m))

        Mag = np.apply_along_axis(Mag_Dis,1,data1)
        #Q25 = np.quantile(Mag,0.25,axis=0)
        Q50 = np.quantile(Mag,0.5,axis=0)
        #Q75 = np.quantile(Mag,0.75,axis=0)
        #IQR = Q75-Q25
        #CV = IQR/(Q50+8e-03)
        #CV =  std(Mag,axis=0)/(mean(Mag,axis=0)+8e-03)

        CV = np.std(Mag,axis=0)/(Q50+8e-03)

        np.savetxt(path_la_sali+"CV_%s_%s.txt"%(la1, la2),CV.T)
        return(CV)
    """