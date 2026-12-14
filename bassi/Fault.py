"""
bassi fault object 

Francisco

"""



import numpy as np
from scipy.interpolate import griddata
from matplotlib.pyplot import subplots
from json import load
from pandas import read_csv
import geopandas as gpd
from shapely import Polygon


class fault:
    """
        name: name of the fault, must coincide with folder name containing subsequent 
        Fault data, and Event folders.
        rot_ang: rotation angle of Fault with respect to the East Direction
        shape: shape of fault (number of rows, number of columns)
        sfsize: size of each subfault in Km (row width, column width)
        rootdir: root directory where Fault Folder is located.
        
    """
    def __init__( self, region, name, rootdir, version="1"):
        self.region = region
        self.name = name
        self.rootdir = rootdir + "SSEs/" + self.region + "/"
        self.version = version

        ### Read the region map info from map.json and
        ### the map into GeoPandas
        path = self.rootdir
        self.region_map_info = load( open( path + "map.json"))
        self.region_map = gpd.read_file( path + self.region_map_info['fnam'])
        self.region_map = self.region_map.set_crs( self.region_map_info['crs'], allow_override=True) 
        ### Change to the world projection for plotting
        self.region_map = self.region_map.to_crs("epsg:4326") 

        ### Read the fault info from sfs#.json
        path = path + self.name + "/"        
        self.fault_info = load( open( path + "sfs" + self.version + ".json") )
        
        self.rot_ang = self.fault_info['rot_ang']
        self.shape = tuple(self.fault_info['shape'])
        self.dim = self.shape[0] * self.shape[1]
        self.sfsize = self.fault_info['sfsize']
        self.row_width = self.sfsize[0]
        self.col_width = self.sfsize[1]
        
        print("Reading subfault coordinates.")
        
        self.coor = read_csv( path + self.fault_info['coor'], sep=",", index_col=0)
        if self.dim != self.coor.shape[0]:
            print("Wrong dimesion of coordinates:", self.dim, "coor dim", self.coor.shape[0])
        
        
        print("Reading weigh matrix.")
        self.W = read_csv( path + self.fault_info['W'], sep=',', index_col=0)
        if self.dim != self.W.shape[0]:
            print("Wrong dimesion of W Matrix:", self.dim, "W dim", self.W.shape[0])
        
        ### Have the x, y, z coordinets of the sub-fualts into a
        ### GeoPandas data frame and include the slip
        sfcoorx = self.coor['E'].to_numpy()
        sfcoory = self.coor['N'].to_numpy()
        #sfcoorz = self.sf_z.to_numpy()
        ### Coordinates in GeoPandas with the crs used (already .flatten())
        self.sf_locs = gpd.points_from_xy( sfcoorx, sfcoory,
                            crs=self.fault_info['crs'])
        self.gdf = gpd.GeoDataFrame( np.zeros(self.dim), geometry=self.sf_locs,
                              crs=self.fault_info['crs'])


        ### Make the same list but now with rectangles, for plotting
        self.rectangles = self.sf_locs.copy()
        c = lambda p: np.array([p.x,p.y])
        ### These are the spaces between points as vectors
        Delta_s = c(self.sf_locs[1]) - c(self.sf_locs[0])
        Delta_d = c(self.sf_locs[self.shape[0]]) - c(self.sf_locs[0])
        ### divide by 2 and then shrink 20 %
        Delta_s = 0.8 * 0.5 * Delta_s
        Delta_d = 0.8 * 0.5 * Delta_d
        for i in range(self.sf_locs.shape[0]):
            p = c(self.sf_locs[i])
            coords = [ p + (-Delta_s + Delta_d), p + ( Delta_s + Delta_d),
                       p + ( Delta_s - Delta_d), p + (-Delta_s - Delta_d)]
            self.rectangles[i] = Polygon(coords)

    def WeightMat(self):
        """Returns Weight Matrix for Fault Config as Numpy array.  Returns
            W: numpy.array
        """
        return self.W.to_numpy()

    def rows(self):
        """Returns number of rows, along deep, of Subfault Configuration.  Returns.
        nrows:int"""
        return(self.shape[0])

    def cols(self):
        """Returns number of columns, along strike, of Subfault Configuration
        ncols:int
        """
        return(self.shape[1])
    
    def sf_coor_crs(self):
        """Returns the CRS of the coordinate system used for the sub-faults."""
        return self.fault_info['crs']
    
    def sf_x_coords(self): #, filename="sfcoorx.txt"):
        """Returns Subfaults East coordinates as Pandas Dataframe ( CRS not assigned.).
            Returns
            pandas.Dataframe
        """
        return self.coor['E']
    
    def sf_y_coords(self): #, filename="sfcoory.txt"):
        """Returns Subfaults North coordinates as Pandas Dataframe (CRS not assigned).
            Returns
            pandas.Dataframe
        """
        return self.coor['N']
    
    def sf_z_coords(self): #,filename="sfcoorz.txt"):
        """Returns Subfaults Vertical Depths as Pandas Dataframe.
            Returns
            pandas.Dataframe
        """
        return self.coor['Z']

    def Data_to_GP( self, M):
        """Make a GeoPandas data frame of the fault, filled with
           the data in M.  The shape of the array M most be
           self.dim .
           Returns the GeoPanda data frame, in the standard world projection
            epsg:4326 .
        """
        
        gdf = gpd.GeoDataFrame( M, geometry=self.rectangles,
                              crs=self.fault_info['crs'])
                
        return gdf.to_crs("epsg:4326")
        
    def Make_Countor( self, num=100):
        """Make the mesh ready to plot with coutor for the
           level courves of the fault.
           
           Retruns a num x num grid,
           x, y, and the levels z
        """
        
        ### The trick is to use the regular matplolib countor ploting function
        ### using an interpolation of the scipy.interpolate.griddata function
        ### of the depths of the fault
        coor = self.gdf.to_crs("epsg:4326").get_coordinates()
        sfcoorx = coor['x'].to_numpy().reshape(self.shape)
        sfcoory = coor['y'].to_numpy().reshape(self.shape)
        sfcoorz = abs(self.coor['Z'].to_numpy()/(1e3))

        x = np.linspace(sfcoorx.min(), sfcoorx.max(), num=100)
        y = np.linspace(sfcoory.min(), sfcoory.max(), num=100)
        #zi = griddata(x, y, z, xi, yi, interp='nn') # You could also take a look to scipy.interpolate.griddata
        z = griddata((sfcoorx.flatten(), sfcoory.flatten()), sfcoorz.flatten(), (x[None,:], y[:,None]), method='cubic')

        return x, y, z
    
    def Plot_Data( self, M, legend_label="Slip Magnitude (m)",
                    # Ploting options for the map
                    color='snow', edgecolor='gray',
                    # Ploting options for the fault (gp.plot)
                    cmap="YlOrRd", alpha=0.6, legend=True,
                    legend_kwds={'location':'right',
                                 "shrink":0.5,
                                 "label": "legend_label above",
                                 "pad":0.04},
                    # Ploting options for the levels curves of the fault
                    num=100, colors="gray",
                    ax=None
                    ):
        """Plot data M, with same dim as the fault (self.dim)
           as values for each subfault (e.g. meadian of norms or CV).
           If num not None, it most be a number (100), with the size of the
           gridd for the level courves of the fault.  If None, does not ployt
           the level curves.
        """
        legend_kwds['label'] = legend_label
        if ax is None:
            fig, ax = subplots(figsize=( 7, 7))

        self.grid = self.Data_to_GP( M )
        self.region_map.plot( color='snow', edgecolor='gray', ax=ax)
        self.grid.plot( cmap=cmap, alpha=alpha, legend=legend, column=0,
                legend_kwds=legend_kwds, ax=ax)

        if num is not None:
            x, y, z = self.Make_Countor()
            self.collec_poly = ax.contour( x, y, z, levels=self.fault_info['contour_levels'],
                                     vmax=abs(z).max(), vmin=-abs(z).max(), colors="gray")

        #gdf.plot(ax=ax,color="greenyellow",marker="^",edgecolor="black",markersize=300)
        ax.set_xlim(self.fault_info['plt_area_long'])
        ax.set_ylim(self.fault_info['plt_area_lati'])
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")

        return ax
        










