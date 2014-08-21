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

    // Methods
    /** @param storageLevel <code>int</code>
     * throws <code>PotentialOperationException</code>
     * */
    public void distributeEvidence (StorageLevel storageLevel, String networkType)
    {
        // To adapt message
        List<TablePotential> posteriorPotential = new ArrayList<>();
        for (ClusterOfVariables childClique : getChildren ())
        {
            // [a.m.] Potential upgoingChildMessage = childClique.getUpgoingMessage (storageLevel);
            List<Potential> upgoingChildMessage = new ArrayList<>();
            upgoingChildMessage.add(probabilityPotentialPosition,childClique.getUpgoingMessage (storageLevel,networkType).get(probabilityPotentialPosition));

            /* [a.m.] Potential posteriorMarginalized = DiscretePotentialOperations.marginalize (posteriorPotential,
                    childClique.getSeparatorVariables ()); */

            Potential posteriorMarginalized = DiscretePotentialOperations.marginalize (posteriorPotential.get(probabilityPotentialPosition),
                    childClique.getSeparatorVariables ());


            TablePotential division = DiscretePotentialOperations.divide (posteriorMarginalized,
                    upgoingChildMessage.get(0));
            List<TablePotential> potentials =  new ArrayList<TablePotential> ();
            potentials.add (division);
            // [a.m.] potentials.add (childClique.getPosteriorPotential (storageLevel));
            potentials.add (childClique.getPosteriorPotential (storageLevel,networkType).get(probabilityPotentialPosition));
            // [a.m.] childClique.setPosteriorPotential (DiscretePotentialOperations.multiply (potentials));
            posteriorPotential.clear();
            posteriorPotential.add(probabilityPotentialPosition,DiscretePotentialOperations.multiply(potentials));
            childClique.setPosteriorPotential(posteriorPotential);

            childClique.distributeEvidence (storageLevel,networkType);
        }
    }

    /**
     * @param variablesList <code>ArrayList</code> of <code>Variable</code>
     * @return <code>true</code> if all the variables in
     *         <code>variablesList</code> are included in the clique variables
     */
    public boolean containsAll (List<Variable> variablesList)
    {
        if (variables.containsAll (variablesList))
        {
            return true;
        }
        return false;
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