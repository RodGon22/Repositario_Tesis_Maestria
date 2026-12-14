"""
bassi event object 

Francisco

"""



import os

import pandas as pd
import numpy as np
from scipy.stats import multivariate_normal

from json import load, dump

from .Functions import makedir, Create_S0_A0, Create_Covariance



class event:
    """
        Fault: Fault object describing the Fault configuration of the Event.
        name: name of the Event, must coincide with folder name containing subsequent 
              Event data, and Analysis folders.

        a json file is read with th event (SSE) information at:
            
            Fault.rootdir + name + version + ".json"
            

        """
    def __init__(self, Fault, name, version="1"):

        self.Fault = Fault
        self.name = name
        self.version = version
        self.wkdir = Fault.rootdir + Fault.name + "/"+name+"/"
        ### Read json file with event info
        self.event_info = load( open( self.wkdir + self.name + self.version + ".json") )
        ### Read csv file with stations names and locations
        self.stats = pd.read_csv( self.wkdir + self.event_info['stats_file'])
        self.nsli = self.stats.shape[0] # Number of stations
        
        self.U = None
        self.U_synt = None
        try:
            ### Read file with desplacements data U, pandas DataFrame
            self.U_pd = pd.read_csv( self.wkdir + self.event_info['U_file'])
            ### Have it aa a self.nsli*3 x 1 column vector
            self.U = self.U_pd[["Ux","Uy","Uz"]].to_numpy().flatten()
        except:
            print("\t Warning: Observations not defined")
        self.NE_direction = self.event_info['NE_direction']

        self.Z_positive = self.event_info['Z_positive'] #self.fault.fault_info['Z_positive']
        ### Read the traction file, this should read a
        ### nsli * 3 X Fault.dim * 2 matrix
        self.T = np.loadtxt(self.wkdir + self.event_info['T_file'])
        if (self.T.shape[0] != self.nsli*3):
            print("Shape of tractions matrix in %s incorrect" % (self.wkdir + self.event_info['T_file'],))
            print("Number of rows is %d, while number of stations*3= %d" % (self.T.shape[0], self.nsli*3))
            raise
        if (self.T.shape[1] != self.Fault.dim*2):
            print("Shape of tractions matrix in %s incorrect" % (self.wkdir + self.event_info['T_file'],))
            print("Number of columns is %d, while number of sub-faults*2 = %d" % (self.T.shape[1], self.Fault.dim*2))
            raise


    def stats_np(self):
        """Returns stats data as numpy array."""
        return self.stats.to_numpy()
        
    def stats_df(self,stats_name):
        """Returns stats data as pandas.Dataframe"""
        return self.stats

    def reshape_U(self):
        """Reshapes U obs. column vector as matrix (number of stations) X 3."""
        return self.U.reshape(( self.nsli, 3))

    
    def U_rot(self):
        """Rotates (and redefines) data U along fault direction.
           Returns Rotated U
        """
        if self.U is None:
            print("U observations not defined")
            return None

        rotang = self.Fault.rot_ang
        Z_positive = self.Z_positive
        sign=1
        if (Z_positive):
            sign=-1
        R = np.array([[np.cos(np.radians(rotang)),-np.sin(np.radians(rotang)),  0],
                       [np.sin(np.radians(rotang)),np.cos(np.radians(rotang)),  0],
                       [0, 0, sign,]])
        U_rot = (self.reshape_U() @ R.T).faltten()
        return U_rot
            
    def create_synthetic(self, name, la1, la2, sig2_bet, mode1, 
                          Sn, Se, Sv, beta1, beta2,
                          two_mode = False, mode2=None):
        
        """
        Simulate synthetic data, using the tranctions, weights and therefore,
        station locations as in self.Fault information.
        
        With these parameters parameters:
        ----------
        la1 : float
            Correlation length for the strike component.
        la2 : float
            Correlation length for the dip component.
        sig2_bet : float
            variance of the prior distribution; sig_beta^2.
        mode1: int
            index of subfault which would contain the highest slip magnitude

        Sn: float
            standard deviation of displacements in North Direction
        Se: float
            standard deviation of displacements in East Direction
        Sv: float
            standard deviation of displacements in Vertical Direction
        beta1:float
            along strike precision for prior precision Matrix
        beta2:float
            along dip precision for prior precision Matrix

        two_mode : bolean, optional
            If two_mode = True simulate the synthetic data with two modes. The default is False.
        mode2: int
            index of subfault which would contain the other highest slip magnitude


        - Weight Matrix W is obtained from Fault.WeightMat()
        
        Returns
        -------
        None.

        """
        #path = self.Fault.rootdir
        #path_Fault = path+self.Fault.name+"/"
        #path_Event=self.wkdir
        #path_la = path_Event+ "Sim_la1_%s_la2_%s/" % (la1, la2)
        path_synthetic = self.wkdir + name + "/" #Synthetic_la1_%s_la2_%s/" % (la1, la2)
            
        # Create the path for the synthetic data
        makedir(path_synthetic)
        #makedir(path_la)
        
        # # To use the real cases to faound the maximun splip
        # simu_goog = np.loadtxt(path_synthetic + "sim1m1570000.txt")  
        # des = np.quantile(simu_goog,0.5,axis=1)#sim_goog.mean(axis=1)
        # #des = np.loadtxt(path + "DC.out") # Map of la1 = 40 and la2 = 100
        # desx = des[::2]
        # # along dip components
        # desy = des[1::2]
        # # We use the median displacement, for la1 = 40 la2 = 45
        # Magnitud = np.sqrt(desx ** 2 + desy ** 2)/2

        pars = {'Info':"Synthetic data for " + self.Fault.fault_info['name'],
                    'name':name, 'la1':la1, 'la2':la2, 'sig2_bet':sig2_bet, 'mode1':mode1, 
                    'Sn':Sn, 'Se':Se, 'Sv':Sv, 'beta1':beta1, 'beta2':beta2,
                    'two_mode':two_mode, 'mode2':mode2}

        ni=self.Fault.shape[0]
        nj=self.Fault.shape[1]
        si=self.Fault.sfsize[0]
        sj=self.Fault.sfsize[1]
        W_m=self.Fault.WeightMat()
        S0,A0 = Create_S0_A0(la1, la2, ni, nj, si, sj, beta1, beta2, W_m )
        #A_0 = A0/sig2_bet
        S_0 = S0*sig2_bet
        
        
        # Dimension
        d = 2*ni*nj
        mu_0 = np.repeat(0,d).reshape((d,1)) #  Prior mean
        # Index
        full_index = [i for i in range(d)]
        
        if two_mode: 
            ind_max = np.array([mode1,mode2])
            x_1 = np.array([0.0004, 0.2,-0.002,0.08]).reshape((4,1))
        
            ind_complete_max = 2*ind_max[0]
            ind_complete_2 = 2*ind_max[1]
            # Index of X_1
            index_xi = np.array([ind_complete_max,ind_complete_max+1,ind_complete_2,ind_complete_2+1])
        else:
            ind_max = mode1 #  np.argmax(Magnitud); whrere the maximin slip was found
            # We save only de max displacement X_i = x_i
            x_1 = np.array([0.0004, 0.2]).reshape((2,1))
            #x_1 = np.array([desx[ind_max], desy[ind_max]]).reshape((2,1))
            ind_complete = 2*ind_max # Index in the full vector
            index_xi = np.array([ind_complete,ind_complete+1]) # Index of X_i
        
        # We keep the remaining values; remove index_xi from full_index
        [full_index.remove(i) for i in index_xi]
        
        remain_index = np.array(full_index) # Full index without index_xi
        # X_i|X_{-i}~N(mu_0[remain_index] + np.dot(Sigma21_11, x_1 - mu_1),  Sigma22 + Sigma21_11@Sigma12)
        ind_cov = np.meshgrid(index_xi,index_xi)
        Sigma11 = S_0[ind_cov[0], ind_cov[1]]
        
        Sigma22_aux = S_0[remain_index, :]; #Sigma22 = Sigma22_aux[:, remain_index]
        Sigma21 = Sigma22_aux[:, index_xi]; #Sigma12 = Sigma21.T # Sigma12 = Sigma21_aux[index_xi, :]
        
        Sigma11_inv = np.linalg.inv(Sigma11)
        mu_1 = mu_0[index_xi]
        
        Sigma21_11 = Sigma21@Sigma11_inv
        # Parametert of X_2 | X_1 = x_1
        mu2 = mu_0[remain_index] + np.dot(Sigma21_11, x_1 - mu_1)
        #Sigma2 = Sigma22 + Sigma21_11@Sigma12; #A2 = np.linalg.inv(Sigma2)
        
        D = np.repeat(0., d)
        D[index_xi] = x_1.ravel()
        D[remain_index] = mu2.ravel() # The mean is in the sport!
        
        # # =============================================================================
        # #  Synthetic observations
        # # =============================================================================
        T = self.T
        # =============================================================================
        # Likelihood U|D ~ N(TD,sigma^2 * S); A = inv(S)
        # =============================================================================
        Sigma, A = Create_Covariance(nsli = self.nsli,
                        rotang = self.Fault.rot_ang, Sn=Sn, Se=Se, Sv=Sv)
        TD = np.dot(T, D)
        # Synthetic displacement without noise
        u_sim = multivariate_normal.rvs(mean=TD,cov=Sigma).T
        
        data = np.hstack( (TD.reshape((15,3)), u_sim.reshape((15,3))) )
        df = pd.DataFrame( data=data, index=self.stats['name'], 
                columns=['ExpUx', 'ExpUy', 'ExpUz', 'Ux','Uy','Uz'])
        # Save the synthetic data
        # Synthetic slip
        np.savetxt(path_synthetic + "D.out", D.T) # Slip
        # Synthetic displacements without and with noise
        df.to_csv(path_synthetic + "U_synt.csv")

        # Save simulation ifno as a json file
        dump( pars, open(path_synthetic + "pars.json", "w"), ensure_ascii=True)

        return pars

    def read_synthetic(self, name):
        """Read synthetic data from folder 
            self.wkdir + name + "/" + name, created by self.create_synthetic
        """
        path_synthetic = self.wkdir + name + "/" #Synthetic_la1_%s_la2_%s/" % (la1, la2)
        self.synth_info = load( open( path_synthetic + "pars.json", "r") )
        
        self.U_synt_pd = pd.read_csv( path_synthetic + "U_synt.csv")
        ### Have it as a self.nsli*3 x 1 column vector
        self.U_synt = self.U_pd[["Ux","Uy","Uz"]].to_numpy().flatten()
        # Loadf true synthetic slip
        self.True_D = np.loadtxt( path_synthetic + "D.out") # Slip
         

        
        
        
        
        
        
        

    