/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.inference.Choice;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.GTablePotential;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.core.model.network.potential.operation.PotentialOperations;
import org.openmarkov.inference.huginPropagation.ClusterPropagation.StorageLevel;

import java.util.ArrayList;
import java.util.List;

/**
 * A <code>ClusterOfVariables</code> is a node in a <code>ClusterForest</code>.
 * <p>
 * This is in general a hypernode, in the sense that it contains a set of
 * variables, and each of these variables is represented by a <code>Node</code>.
 * @author marias
 * @author fjdiez
 */
public abstract class ClusterOfVariables
{
    // Attributes for performance test
    public static int              collectEvidenceInvocations    = 0;
    public static int              distributeEvidenceInvocations = 0;

    private static final int probabilityPotentialPosition = 0;
    private static final int utilityPotentialPosition = 1;

    /** Used to form the cluster's name. */
    protected static String        clusterNamePrefix             = "Cluster.";
    /** Cluster's name. */
    protected String               name;
    /** Potentials whose variables are all in the cluster. */
    protected List<TablePotential> priorPotentials;
    /**
     * An <code>evidencePotential</code> has only one variable with a
     * probability of 1.0 one and only one state and 0.0 in the others.
     */
    protected List<TablePotential> evidencePotentials;
    /**
     * Resulting potential of multiplying prior and evidence potentials by the
     * messages received from all its neighbors.
     */
    // a.m. protected TablePotential            posteriorPotential            = null;
    protected List<TablePotential>            posteriorPotential            = null;
    /** Variables in common with another <code>ClusterOfVariables</code>. */
    public List<Variable>     separatorVariables;
    /** Variables in this cluster */
    protected List<Variable>  variables;
    /**
     * Message created in the collect evidence phase, it goes from children to
     * parents with the separator variables.
     */
    //message must hold two table potentials...
    //protected TablePotential            upgoingMessage                = null;
    protected List<TablePotential>            upgoingMessage                = null;
    /**
     * Message created in the distribute evidence phase, it goes from parents to
     * children.
     */
    //message must hold two table potentials...mad
    //protected TablePotential            downgoingMessage              = null;
    protected List<TablePotential>            downgoingMessage              = null;

    private ClusterForest clusterForest = null;
    

    // Constructor
    /**
     * @param clusterForest <code>ClusterForest</code>.
     * @param variables <code>ArrayList</code> of <code>Variable</code>s.
     */
    public ClusterOfVariables (ClusterForest clusterForest, List<Variable> variables)
    {
    	this.clusterForest = clusterForest;
        this.variables = variables;
        // super(null, variables, NodeType.CLUSTER);
        clusterForest.increaseNumNodes ();
        name = clusterNamePrefix + (clusterForest.getNumNodes () - 1);
        priorPotentials = new ArrayList<> ();
        evidencePotentials = new ArrayList<> ();
        separatorVariables = new ArrayList<> ();
    }

    // Methods
    /** @return <code>ArrayList</code> of <code>ClusterOfVariables</code> */
    public List<ClusterOfVariables> getChildren ()
    {
        return clusterForest.getChildren (this);
    }

    /** @return <code>ArrayList</code> of <code>ClusterOfVariables</code> */
    public List<ClusterOfVariables> getParents ()
    {
        return  clusterForest.getParents(this);
    }

    /**
     * @consultation
     * @return The <code>Object</code> associated to this node that contains an
     *         <code>ArrayList</code> of <code>Variable</code>s.
     */
    public List<Variable> getVariables ()
    {
        return new ArrayList<Variable>(variables);
    }

    /** @param potential <code>Potential</code> */
    public void addPriorPotential (TablePotential potential)
    {
        priorPotentials.add (potential);
    }

    /**
     * @consultation
     * @return priorPotentials <code>ArrayList</code> of <code>Potential</code>
     *         s.
     */
    public List<TablePotential> getAssignedPotentials ()
    {
        return priorPotentials;
    }

    /**
     * Calculates the marginalized multiplication of: <code>priorPotentials, 
     * evidencePotentials</code> and the recursively collected evidence from
     * the children of this <code>ClusterOfVariables</code>.
     * @param storageLevel If its value is 2 the collected evidence is stored in
     *            the <code>posteriorPotential</code> without being marginalized
     *            <code>int</code>
     * @return The marginalized multiplication (<code>Potential</code>).
     */
    public List<TablePotential> collectEvidence(StorageLevel storageLevel)
    // [a.m.] public TablePotential collectEvidence (StorageLevel storageLevel)
    {

        // TODO: utility nill nodes, value 0  (sum)
        // TODO: chance nill nodes, value 1   (product)

        /* TODO: strategy here?!?! Yes,it should be here... OK. So, let's see: it should
        check the nodesbeing eliminated
        inside each clique, follow the order (check javier's email regarding the firts node
        // in the first branch
        // then , like getArcReversalPolicy in CRemoveNodeAREdit
        */

        if (upgoingMessage != null)
        { // It has been calculated before
            return upgoingMessage;
        }
        collectEvidenceInvocations++;
        // adds the prior potentials (only the probability potential) and evidence potentials
        // List<TablePotential> potentials = new ArrayList<> (priorPotentials);
        // TODO a.m. ¿¿¿List of Lists??? It has sense... each "potential" has two parts, chance and utility potential...
        List<List<TablePotential>> potentials = new ArrayList<> ();

        potentials.add(priorPotentials);

        /*
        for (Potential pot:evidencePotentials){
        	potentials.add((TablePotential)pot);
        }
        */

        List<TablePotential> potList;
        // Evidence potentials can be only chance potential
        for (Potential pot:evidencePotentials){
            potList = new ArrayList<>();
            potList.add(probabilityPotentialPosition,(TablePotential)pot);
            potList.add(utilityPotentialPosition, null);
            potentials.add(potList);
        }

        // recursively invokes collectEvidence on its children
        // and add the collected potentials
        for (ClusterOfVariables child : getChildren ())
        {
        	// [a.m.] potentials.add (child.collectEvidence (storageLevel));
            potentials.add(child.collectEvidence(storageLevel));
        }

        // *******
        // *******
        // artasom

        // @TODO: check this is right...
        // en cualquier caso, la red ha sido compilada, no? por lo que las utilidades están sumadas
        // y sólo puede ser una, no?

        // At this point the net has been for sure compiled. This means
        // that all the potentials (chance and utility)
        // have been reduced to one per clique

    	List<TablePotential> utilityPriorPotentials = new ArrayList<>();

        utilityPriorPotentials.add(priorPotentials.get(utilityPotentialPosition));
    	/*
        for (TablePotential pPotential : potentials) {
    		if (pPotential.getPotentialRole() == PotentialRole.UTILITY) {
    			utilityPriorPotentials.add(pPotential);
    		}
    	}
    	potentials.removeAll(utilityPriorPotentials);
    	*/
        // *******
        // *******

        
        boolean isRootClique = separatorVariables.size () == 0;
        
        // [a.m.] TablePotential collectedEvidence = null;
        List<TablePotential> collectedEvidence;
        
        //posteriorPotential = DiscretePotentialOperations.multiply (potentials);
        posteriorPotential = new ArrayList<>();
        // TODO: this cannot be right... They were compiled, didn't they?
        // TODO: just multipliying the previous ones???

        // Just multiplying before introducing ID was OK. All the potentials were multiplied and then marginalize...
        // Now, we need to separate prior potentials from the old ones...
        // actually, the first list of potentials are the prior potentials...


        posteriorPotential.add(probabilityPotentialPosition, DiscretePotentialOperations.multiply(getPotentials(potentials,PotentialRole.CONDITIONAL_PROBABILITY))); //potentials
        // TODO: eliminated from the posterior. Lately it will need to be added, again... How?
        ////posteriorPotential.add(utilityPotentialPosition, priorPotentials.get(utilityPotentialPosition));


        // TODO: in the compile prior potentials, null or fixed potential for the missing ones, if any
        List<TablePotential> sumPotential = new ArrayList<>();
        sumPotential.add(DiscretePotentialOperations.sum(getPotentials(potentials, PotentialRole.UTILITY)));
        sumPotential.add(posteriorPotential.get(probabilityPotentialPosition));
        posteriorPotential.add(utilityPotentialPosition, DiscretePotentialOperations.multiply(sumPotential));


        // [a/m/]
        // upgoing message being adapted to include the utility...
        /*

        upgoingMessage = (isRootClique) ? posteriorPotential
                                       : DiscretePotentialOperations.marginalize (posteriorPotential,
                                                                                  separatorVariables);
		
        */

        // TODO: here (also in priorPotentials???) check if the variables are decision or not and the order!
        // TODO: here, strategy also when deleting decision variable (?)

        // TODO: about the strategy. The variables being elimimnated are those that are in the clique but not in the separator... Check which ones are, in which order they where eliminated and if any of them are decision ones....

        // TODO: here we need to do the max over decision variables!!!

        // TODO: So.... separator variables: ONLY FOR CHANCE VARIABLES. Here we have to take out the decision vble!


        upgoingMessage = new ArrayList<>();
        
    	// @@@
        // artasom
        // [a.m.] 
        ////upgoingMessage.addAll (utilityPriorPotentials);

        // @TODO: check this is right...
        // en cualquier caso, la red ha sido compilada, no? por lo que las utilidades están sumadas
        // y sólo puede ser una, no?

        // Esto está mal, está claro. Ver jensen1994b pag.371

        // TODO: check next statement
        // If there is no elimination order, we are not dealing with and
        // strong junction tree. if there is, we need to check if more than one chance variable is being eliminated
        // in which case, there is an order for the marginalization. Also, if there is any
        // Decision variable being eliminated, we have to maximalize by it.
        List<Variable> chanceVariablesBeingEliminated = new ArrayList<>();
        List<Variable> decisionVariablesBeingEliminated = new ArrayList<>();
        List<Variable> chancesVariablesRemaining;
        List<Variable> chanceVariablesBeingEliminatedOrdered;
        List<Variable> decisionVariablesRemaining;
        List<Variable> decisionVariablesBeingEliminatedOrdered;
        TablePotential chanceMarginalizedMaximizedPotential = null;
        TablePotential utilityMarginalizedMaximizedPotential = null;

        ArrayList<Variable> clusterForestDecisionVariables = clusterForest.getDecisionVariables();
        ArrayList<Variable> clusterForestVariableEliminationOrder = clusterForest.getVariableEliminationOrder();

        if (isRootClique) {
            upgoingMessage.add (probabilityPotentialPosition,posteriorPotential.get(probabilityPotentialPosition));
            upgoingMessage.add(utilityPotentialPosition,posteriorPotential.get(utilityPotentialPosition));
        }
        else {
            // Todo: this will not fit.. It can be null or size 0 and still need to come in...
            if (clusterForestVariableEliminationOrder != null) {
                if (clusterForestVariableEliminationOrder.size() > 0) {
                    // First, we separate the decision and chances variables in the clique
                    for (Variable cliqueVariable : getVariables()) {
                        if (clusterForestDecisionVariables.contains(cliqueVariable)) {
                            decisionVariablesBeingEliminated.add(cliqueVariable);
                        } else {
                            chanceVariablesBeingEliminated.add(cliqueVariable);
                        }
                    }
                    // Then, those variables in the separator are removed from the lists,
                    // to get only the variables that are to be eliminated
                    chanceVariablesBeingEliminated.removeAll(separatorVariables);
                    decisionVariablesBeingEliminated.removeAll(separatorVariables);
                    // Should any of these list have more than one item, they have to be ordered
                    if (chanceVariablesBeingEliminated.size() > 1) {
                        // Then, this variables need to be ordered according the elimination order
                        // So, again, the original variable elimination order is taken.
                        chancesVariablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                        // And the variables to be eliminated are removed from the list
                        chancesVariablesRemaining.removeAll(chanceVariablesBeingEliminated);
                        // Again, the original variable elimination order is taken.
                        chanceVariablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                        // And finally, the variables that are not eliminated are removed, to get the variables
                        // that are about to be eliminated ordered according to the elimination order
                        chanceVariablesBeingEliminatedOrdered.removeAll(chancesVariablesRemaining);
                    } else {
                        chanceVariablesBeingEliminatedOrdered = chanceVariablesBeingEliminated;
                    }
                    if (decisionVariablesBeingEliminated.size() > 1) {
                        // And the same process with the decision variables
                        decisionVariablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                        decisionVariablesRemaining.removeAll(decisionVariablesBeingEliminated);
                        decisionVariablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                        decisionVariablesBeingEliminatedOrdered.removeAll(decisionVariablesRemaining);
                    } else {
                        decisionVariablesBeingEliminatedOrdered = decisionVariablesBeingEliminated;
                    }
                    // So, at this point, we have the variables that must be marginalized and maximazed,
                    // and in order, if needed. So we can itetare over the lists, if it is not the root clique...

                    chanceMarginalizedMaximizedPotential = posteriorPotential.get(probabilityPotentialPosition);
                    utilityMarginalizedMaximizedPotential = posteriorPotential.get(utilityPotentialPosition);

                    // First, we start with the marginalization
                    for (Variable chanceVariable : chanceVariablesBeingEliminatedOrdered) {
                        chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, chanceVariable);
                        utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, chanceVariable);
                    }

/*                    upgoingMessage.add (probabilityPotentialPosition, (isRootClique) ? posteriorPotential.get(probabilityPotentialPosition)
                            : DiscretePotentialOperations.marginalize (posteriorPotential.get(probabilityPotentialPosition),
                            separatorVariables));*/

/*                    upgoingMessage.add(utilityPotentialPosition, (isRootClique) ? posteriorPotential.get(utilityPotentialPosition)
                            : DiscretePotentialOperations.marginalize(posteriorPotential.get(utilityPotentialPosition),
                            separatorVariables));*/

                    // Then, we continue with the maximization
                    List<GTablePotential<Choice>> gResult = new ArrayList<>();
                    for (Variable decisionVariable : decisionVariablesBeingEliminatedOrdered) {
                        chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, decisionVariable)[0];
                        utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, decisionVariable)[0];
                        gResult.add((GTablePotential<Choice>) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, decisionVariable)[1]);
                    }

                    upgoingMessage.add(probabilityPotentialPosition, chanceMarginalizedMaximizedPotential);
                    upgoingMessage.add(utilityPotentialPosition, utilityMarginalizedMaximizedPotential);


                    // TODO: explain this step, should it work...
                    // To store util(sep) / pot(sep) so the recursivity works !!!

/*                    upgoingMessage.set(utilityPotentialPosition, DiscretePotentialOperations.divide(upgoingMessage.get(utilityPotentialPosition),
                            upgoingMessage.get(probabilityPotentialPosition)));*/
                        upgoingMessage.set(utilityPotentialPosition, DiscretePotentialOperations.divide(utilityMarginalizedMaximizedPotential,
                                chanceMarginalizedMaximizedPotential));


                }
            }

            // We are not dealing with decision or utilities
            else {
                upgoingMessage.add(utilityPotentialPosition, null);
            }
        }

        // TODO: test to have MEU calculated...
        if (isRootClique) {
            for (Variable cliqueVariable : getVariables()) {
                if (clusterForestDecisionVariables.contains(cliqueVariable)) {
                    decisionVariablesBeingEliminated.add(cliqueVariable);
                }    else {
                    chanceVariablesBeingEliminated.add(cliqueVariable);
                }
            }

            // Should any of these list have more than one item, they have to be ordered
            if (chanceVariablesBeingEliminated.size() > 1) {
                // Then, this variables need to be ordered according the elimination order
                // So, again, the original variable elimination order is taken.
                chancesVariablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                // And the variables to be eliminated are removed from the list
                chancesVariablesRemaining.removeAll(chanceVariablesBeingEliminated);
                // Again, the original variable elimination order is taken.
                chanceVariablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                // And finally, the variables that are not eliminated are removed, to get the variables
                // that are about to be eliminated ordered according to the elimination order
                chanceVariablesBeingEliminatedOrdered.removeAll(chancesVariablesRemaining);
            } else {
                chanceVariablesBeingEliminatedOrdered = chanceVariablesBeingEliminated;
            }
            if (decisionVariablesBeingEliminated.size() > 1) {
                // And the same process with the decision variables
                decisionVariablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                decisionVariablesRemaining.removeAll(decisionVariablesBeingEliminated);
                decisionVariablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                decisionVariablesBeingEliminatedOrdered.removeAll(decisionVariablesRemaining);
            } else {
                decisionVariablesBeingEliminatedOrdered = decisionVariablesBeingEliminated;
            }
            // So, at this point, we have the variables that must be marginalized and maximazed,
            // and in order, if needed. So we can itetare over the lists, if it is not the root clique...

            chanceMarginalizedMaximizedPotential = posteriorPotential.get(probabilityPotentialPosition);
            utilityMarginalizedMaximizedPotential = posteriorPotential.get(utilityPotentialPosition);

            // TODO: should it work, to respect elim - max - elim - max order!!! YES !!!
            chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(0));
            utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(0));

            chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(1))[0];
            utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(1))[0];

            chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(2));
            utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(2));

            chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(3))[0];
            utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, clusterForestVariableEliminationOrder.get(3))[0];

            // First, we start with the marginalization
            for (Variable chanceVariable : chanceVariablesBeingEliminatedOrdered) {
                chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, chanceVariable);
                utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, chanceVariable);
            }

            // Then, we continue with the maximization
            List<GTablePotential<Choice>> gResult = new ArrayList<>();
            for (Variable decisionVariable : decisionVariablesBeingEliminatedOrdered) {
                chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, decisionVariable)[0];
                utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, decisionVariable)[0];
                gResult.add((GTablePotential<Choice>) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, decisionVariable)[1]);
            }
            upgoingMessage.add(probabilityPotentialPosition, chanceMarginalizedMaximizedPotential);
            upgoingMessage.add(utilityPotentialPosition, utilityMarginalizedMaximizedPotential);
        }


    	// artasom
    	// @@@

        collectedEvidence = upgoingMessage;
        // TODO: with this storage, the utility variable name is lost !!!
        switch (storageLevel)
        {
            case NO_STORAGE :
            {
                // Delete upgoing message 
                upgoingMessage = null;
                break;
            }
            case MEDIUM :
            {
                // Delete posterior potential
                posteriorPotential = null;
                break;
            }
            case FULL :
            {
                // Do nothing
                break;
            }
        }
        return collectedEvidence;
    }

    List<TablePotential> getPotentials (List<List<TablePotential>> potentials, PotentialRole potentialRole) {
        List<TablePotential> potentialsByRole = new ArrayList<>();
        int position;
        if (potentialRole == PotentialRole.UTILITY) {
            position = utilityPotentialPosition;
        }
        else {
            position = probabilityPotentialPosition;
        }

        for (List<TablePotential> potential : potentials) {
            potentialsByRole.add(potential.get(position));
        }
        return potentialsByRole;
    }

    /**
     * Sends a message to each child. The message is the multiplication of:
     * <code>priorPotentials, evidencePotentials</code> and the upgoing messages
     * from its other children
     * @param storageLevel
     */
    public void distributeEvidence (StorageLevel storageLevel)
    {
        // stores the product of priorPotentials, evidencePotentials, and
        // the downgoingMessage
    	TablePotential intermediateProduct = getIntermediateProduct ();
        // sends a downgoingMessage to each child;
        // this message is the product of the intermediateProduct multiplied
        // by the upgoing messages from its other children
    	List<ClusterOfVariables> children = getChildren ();
    	List<ClusterOfVariables> otherChildren = null;
        for (ClusterOfVariables child : children)
        {
            List<TablePotential> potentials = new ArrayList<> ();
            potentials.add (intermediateProduct);
            otherChildren = new ArrayList<> ();
            otherChildren.addAll (children);
            otherChildren.remove (child);
            for (ClusterOfVariables otherChild : otherChildren)
            {
            	// [a.m.] potentials.add (otherChild.getUpgoingMessage (storageLevel));
            	potentials.addAll (otherChild.getUpgoingMessage (storageLevel));
            }
            child.setDowngoingPotential (DiscretePotentialOperations.multiplyAndMarginalize (potentials,
                                                                                             child.getSeparatorVariables ()));
            child.setPosteriorPotential (child.getPosteriorPotential (storageLevel));
        }
    }

    /**
     * @return The product of prior potentials, evidence potentials and the
     *         downgoing message if it exists (does not exist in root clusters).
     */
    private TablePotential getIntermediateProduct ()
    {
        // adds the prior potentials and evidence potentials
        List<TablePotential> potentials = new ArrayList<> ();
        potentials.addAll (priorPotentials);
        potentials.addAll (evidencePotentials);
        // downgoingMessage is null for root clusters
        if (downgoingMessage != null)
        {
        	// [a.m.] potentials.add (downgoingMessage);
        	potentials.addAll (downgoingMessage);
        }
        // stores the product of priorPotentials, evidencePotentials, and
        // the downgoingMessage
        if (potentials.size () == 0)
        {
            return null;
        }
        return DiscretePotentialOperations.multiply (potentials);
    }

    /** @param child <code>ClusterOfVariables</code>.
     * @param storageLevel <code>int</code>. 
     * @return The <code>Potential</code> sended to <code>child</code>. */
    protected Potential getDowngoingPotential (ClusterOfVariables child, StorageLevel storageLevel)
        throws Exception
    {
    	TablePotential intermediateProduct = getIntermediateProduct ();
        // sends a downgoingMessage to each child;
        // this message is the product of the intermediateProduct multiplied
        // by the upgoing messages from its other children
    	List<ClusterOfVariables> children = getChildren ();
    	List<ClusterOfVariables> otherChildren = null;
        List<TablePotential> potentials = new ArrayList<TablePotential> ();
        if (intermediateProduct != null)
        {
            potentials.add (intermediateProduct);
        }
        otherChildren = new ArrayList<ClusterOfVariables> ();
        otherChildren.addAll (children);
        otherChildren.remove (child);
        for (ClusterOfVariables otherChild : otherChildren)
        {
        	// [a.m.] potentials.add (otherChild.getUpgoingMessage (storageLevel));
            potentials.addAll (otherChild.getUpgoingMessage (storageLevel));
        }
        return PotentialOperations.multiplyAndMarginalize (potentials,
                                                           child.getSeparatorVariables ());
    }

    /**
     * @param storageLevel <code>int</code>.
     * @return posteriorPotential <code>Potential</code>.
     * @throws <code>PotentialOperationException</code>
     */
    // a.m. public TablePotential getPosteriorPotential (StorageLevel storageLevel)
    public List<TablePotential> getPosteriorPotential (StorageLevel storageLevel)
    {
        if (posteriorPotential != null)
        {
            return posteriorPotential;
        }
        // adds the prior potentials and evidence potentials
        List<TablePotential> potentials = new ArrayList<>(priorPotentials);
        potentials.addAll (evidencePotentials);
        // recursively invokes collectEvidence on its children
        // and add the collected potentials
        List<ClusterOfVariables> children = getChildren ();
        for (ClusterOfVariables child : children)
        {
        	// [a.m.] potentials.add (child.collectEvidence (storageLevel));
        	potentials.addAll (child.collectEvidence (storageLevel));
        }
        // a.m. return DiscretePotentialOperations.multiply (potentials);
        return (List<TablePotential>) DiscretePotentialOperations.multiply (potentials);
    }

    /** @param posteriorPotential <code>Potential</code>. */
    // a.m. public void setPosteriorPotential (TablePotential posteriorPotential)
    public void setPosteriorPotential (List<TablePotential> posteriorPotential)
    {
        this.posteriorPotential = posteriorPotential;
    }

    /** @param potential <code>Potential</code>. */
    public void addEvidencePotential (TablePotential potential)
    {
        evidencePotentials.add (potential);
    }

    /**
     * @return separatorVariables <code>ArrayList</code> of <code>Variable</code>
     *         s.
     */
    public List<Variable> getSeparatorVariables ()
    {
        return separatorVariables;
    }

    /**
     * @argCondition <code>separatorVariables</code> must be included in
     *               <code>cliqueVariables</code>.
     * @param separatorVariables <code>ArrayList</code> of <code>Variable</code>
     *            s.
     */
    public void setSeparatorVariables (List<Variable> separatorVariables)
    {
        this.separatorVariables = separatorVariables;
    }

    /**
     * @param storageLevel <code>int</code>.
     * @return upgoingMessage <code>Potential</code>.
     * @throws <code>PotentialOperationException</code>.
     */
    public List<TablePotential> getUpgoingMessage (StorageLevel storageLevel)
    // [a.m.] public TablePotential getUpgoingMessage (StorageLevel storageLevel)
    {
        if (upgoingMessage != null)
        {
            return upgoingMessage;
        }
        return collectEvidence (storageLevel);
    }

    /** @return name <code>String</code>. */
    public String getName ()
    {
        return name;
    }

    /**
     * Multiplies the priorPotentials and replaces them with the product. 
     * It does the same recursively in its children
     * @throws <code>PotentialOperationException</code>.
     */
    public void compilePriorPotentials ()
    {
    	
    	// @@@
    	// artasom
    	List<TablePotential> utilityPriorPotentials = new ArrayList<>();
    	for (TablePotential pPotential : priorPotentials) {
    		if (pPotential.getPotentialRole() == PotentialRole.UTILITY) {
                utilityPriorPotentials.add(pPotential);
    		}
    	}
    	priorPotentials.removeAll(utilityPriorPotentials);
    	// artasom
    	// @@@
    	
        if (separatorVariables.size () == 0)
        { // root clique, without separator
            if (priorPotentials.size () > 1)
            {
            	TablePotential priorPotential = DiscretePotentialOperations.multiply (priorPotentials);
                priorPotentials.clear ();
                priorPotentials.add (priorPotential);

                // @@@
                // artasom
                // Utilities are added
                TablePotential utilityPriorPotential = DiscretePotentialOperations.sum(utilityPriorPotentials);
                priorPotentials.add(utilityPriorPotential);
                // artasom
                // @@@

            }
        }
        else
        { // no root clique, with separator
        	TablePotential priorPotential = DiscretePotentialOperations.multiplyAndMarginalize (priorPotentials,
                                                                                           getVariables ());
            priorPotentials.clear ();
            priorPotentials.add (priorPotential);


            // @@@
            // artasom
            // Utilities are added
            TablePotential utilityPriorPotential = DiscretePotentialOperations.sum(utilityPriorPotentials);
            utilityPriorPotential = DiscretePotentialOperations.marginalize(utilityPriorPotential, getVariables ());
            priorPotentials.add(utilityPriorPotential);
            // artasom
            // @@@
        }

        // recursive call
        List<ClusterOfVariables> children = getChildren ();
        for (ClusterOfVariables child : children)
        {
            child.compilePriorPotentials ();
        }
    }

    /** Overrides <code>toString</code> method. Mainly for test purposes. */
    public String toString ()
    {
        StringBuffer out = new StringBuffer (name);
        out.append (": {");
        for (int i = 0; i < variables.size (); i++)
        {
            out.append( variables.get (i).getName ());
            if (i < variables.size () - 1)
            {
                out.append(", ");
            }
        }
        out.append( "} - ");
        if ((separatorVariables != null) && (separatorVariables.size () > 0))
        {
            out.append(((separatorVariables.size() == 1)? "Separator" : "Separators") +": {");
            for (int i = 0; i < separatorVariables.size (); i++)
            {
                out.append( separatorVariables.get (i).getName ());
                if (i < separatorVariables.size () - 1)
                {
                    out.append(", ");
                }
            }
            out.append("}");
        }
        else
        {
            out.append("No separator");
        }
        out.append(" - ");
        if (posteriorPotential != null)
        {
            // [a.m.] 
            /*
            out.append("Posterior potential: ");
            out.append(posteriorPotential.toShortString ());
             */
            for (TablePotential pp : posteriorPotential) {
            	out.append(pp.toShortString ());
            	out.append(" * ");
            }
            out.append(" - ");
        }
        if (priorPotentials != null && priorPotentials.size () > 0)
        {
            out.append("Prior potentials (" + priorPotentials.size () + "): ");
            for (int i = 0; i < priorPotentials.size (); i++)
            {
                out.append(priorPotentials.get (i).toShortString ());
                if (i < priorPotentials.size () - 1)
                {
                    out.append(", ");
                }                
            }
            out.append(" - ");
        }
        if (evidencePotentials != null && evidencePotentials.size () > 0)
        {
            out.append("Evidence potentials (" + evidencePotentials.size () + "): ");
            for (int i = 0; i < evidencePotentials.size (); i++)
            {
                out.append(evidencePotentials.get (i).toShortString ());
                if (i < evidencePotentials.size () - 1)
                {
                    out.append(", ");
                }                
            }
            out.append(" - ");
        }
        if (upgoingMessage != null)
        {
            // [a.m.] 
            /*
        	out.append("Upgoing message: ");
            out.append(upgoingMessage.toShortString ());
             */
            for (TablePotential um : upgoingMessage) {
            	out.append(um.toShortString ());
            	out.append(" * ");
            }
            
            out.append(" - ");  
        }
        if (downgoingMessage != null)
        {
        	// [a.m.] 
            /*
        	out.append("Downgoing message: ");
            out.append(downgoingMessage.toShortString ());
            */
            for (TablePotential dm : downgoingMessage) {
            	out.append(dm.toShortString ());
            	out.append(" * ");
            }
            
            out.append(" - ");
        }
        return out.toString ();
    }

    /** @param potential <code>Potential</code>. */
    protected void setDowngoingPotential (TablePotential potential)
    {
    	// [a.m.] downgoingMessage = potential;
        downgoingMessage.add(potential);
    }
}
