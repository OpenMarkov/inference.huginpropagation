/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.VariableType;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.inference.huginPropagation.ClusterPropagation.StorageLevel;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

/**
 * Contains a set of variables. The main difference with
 * openmarkov.inference.ClusterOfVariables is in method
 * openmarkov.inference.ClusterOfVariables#distributeEvidence
 * @author marias
 * @author fjdiez
 * @see org.openmarkov.inference.huginPropagation.ClusterOfVariables
 */
public class HuginClique extends ClusterOfVariables
{
    // Attributes
    protected static String clusterNamePrefix = "Clique.";
    protected int           cliqueSize        = 0;

    // Constructor
    /**
     * @param huginForest <code>HuginForest</code>
     * @param cliqueVariables <code>ArrayList</code> of <code>Variable</code>
     * @param separatorVariables <code>ArrayList</code> of <code>Variable</code>
     */
    public HuginClique (HuginForest huginForest,
                        List<Variable> cliqueVariables,
                        List<Variable> separatorVariables)
    {
        super (huginForest, cliqueVariables);
        name = clusterNamePrefix + (huginForest.getNumNodes () - 1);
        this.separatorVariables = separatorVariables;
    }

    /**
	 * @param junctionTreeForest A Junction Tree Forest
	 * @param cliqueVariables Variables of the clique
	 * @param separatorVariables Variables that are in the separator
	 * 
	 * TO COMPILE !
	 * 
	 */
	public HuginClique(JunctionTreeForest junctionTreeForest,
			List<Variable> cliqueVariables, List<Variable> separatorVariables) {
        super (junctionTreeForest, cliqueVariables);
        name = clusterNamePrefix + (junctionTreeForest.getNumNodes () - 1);
        this.separatorVariables = separatorVariables;
	}

	// Methods
    /**
     * @param storageLevel <code>int</code>
     * @throws <code>PotentialOperationException</code>
     * */
    // TODO: this method is not adapted at all to SJT. If needed.
     public void distributeEvidence (StorageLevel storageLevel)
    {
        for (ClusterOfVariables childClique : getChildren ())
        {
            // [a.m.] Potential upgoingChildMessage = childClique.getUpgoingMessage (storageLevel);
            List<TablePotential> upgoingChildMessage = childClique.getUpgoingMessage (storageLevel);
            //Potential posteriorMarginalized = DiscretePotentialOperations.marginalize (posteriorPotential,
            //                                                                           childClique.getSeparatorVariables ());
            Potential posteriorMarginalized = DiscretePotentialOperations.marginalize (posteriorPotential.get(0),
                    childClique.getSeparatorVariables ());
            
            boolean probabilityPotentialFound = false;
            Potential upgoingChildMessageProbability = null;
            Iterator<TablePotential> upgoingChildMessageIterator = upgoingChildMessage.iterator();
           
            while (upgoingChildMessageIterator.hasNext() && !probabilityPotentialFound) {
            	upgoingChildMessageProbability = upgoingChildMessageIterator.next();
            	probabilityPotentialFound = !upgoingChildMessageProbability.isUtility();
            }
                       
            // [a.m.]
            /*TablePotential division = DiscretePotentialOperations.divide (posteriorMarginalized,
                                                                     upgoingChildMessage);*/
            TablePotential division = DiscretePotentialOperations.divide (posteriorMarginalized,
                    upgoingChildMessage.get(0));
            List<TablePotential> potentials = new ArrayList<TablePotential> ();
            potentials.add (division);
            // TODO: review this part, I don't get it... when childClique.getPosteriorPotential (storageLevel) is not null ???
            // NOTE: it seems it is not null in the recursive part of the method
            // [a.m.] potentials.add (childClique.getPosteriorPotential (storageLevel));
            if (childClique.posteriorPotential != null) {
                potentials.add(childClique.getPosteriorPotential(storageLevel).get(0));
            }
            // [a.m.] childClique.setPosteriorPotential (DiscretePotentialOperations.multiply (potentials));
            List <TablePotential> childCliquePosteriorPotential = new ArrayList<>();
            childCliquePosteriorPotential.add(DiscretePotentialOperations.multiply (potentials));
            childClique.setPosteriorPotential(childCliquePosteriorPotential);

            childClique.distributeEvidence (storageLevel);

            ArrayList<TablePotential> auxPotentials = new ArrayList<> ();
            auxPotentials.add (division);
            // a.m. TablePotential oldChildPosteriorPotential = childClique.getPosteriorPotential (storageLevel);
            List<TablePotential> oldChildPosteriorPotential = childClique.getPosteriorPotential (storageLevel);
            // a.m. auxPotentials.add (oldChildPosteriorPotential);
            auxPotentials.addAll (oldChildPosteriorPotential);
            // a.m. childClique.setPosteriorPotential (DiscretePotentialOperations.multiply (auxPotentials));
            childCliquePosteriorPotential.clear();
            childCliquePosteriorPotential.add(DiscretePotentialOperations.multiply(auxPotentials));
            childClique.setPosteriorPotential(childCliquePosteriorPotential);
            childClique.distributeEvidence (storageLevel);
        }
    }

    /**
     * @param variablesList <code>ArrayList</code> of <code>Variable</code>
     * @return <code>true</code> if all the variables in
     *         <code>variablesList</code> are included in the clique variables
     */
    public boolean containsAll (List<Variable> variablesList)
    {
        return variables.containsAll(variablesList);
    }

    /**
     * @return Clique size = product of number of states of variable (all of
     *         them discrete) <code>int</code>
     */
    public int size ()
    {
        if (cliqueSize == 0)
        {
            cliqueSize = 1;
            for (Variable variable : variables)
            {
                if (variable.getVariableType () == VariableType.FINITE_STATES)
                {
                    cliqueSize *= variable.getNumStates ();
                }
            }
        }
        return cliqueSize;
    }
}
