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

import java.io.IOException;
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

    protected static final int probabilityPotentialPosition = 0;
    protected static final int utilityPotentialPosition = 1;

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

    ArrayList<Variable> clusterForestDecisionVariables = null;
    ArrayList<Variable> clusterForestVariableEliminationOrder = null;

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
        clusterForestDecisionVariables = clusterForest.getDecisionVariables();
        clusterForestVariableEliminationOrder = clusterForest.getVariableEliminationOrder();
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
     *
     * Explanation of the procedure of the collection of the evidence.
     * Assuming node Ci precedes Cj in the elimination order,
     * the absorption of the message of Cj by Ci node,
     * is done through a message passing through the separator S as follows:
     *
     * ϕs = ∑(Cj\s) ϕCj
     * ψs = ∑(Cj\s) ϕCj * ψCj
     * ∑ is marginalization operation. Summation in case of probability nodes and
     * maximization function if decision nodes are being treated
     *
     * Then, the message is absorbed by Ci like this
     * ϕCi = ϕCi * ϕs
     * ψCi = ψCi + (ψs / ϕs)
     *
     * @param storageLevel If its value is 2 the collected evidence is stored in
     *            the <code>posteriorPotential</code> without being marginalized
     *            <code>int</code>
     * @return The marginalized multiplication (<code>Potential</code>).
     */
    public List<TablePotential> collectEvidence(StorageLevel storageLevel)
    // [a.m.] public TablePotential collectEvidence (StorageLevel storageLevel)
    {

        List<TablePotential> auxiliaryPotentialsList;

        if (upgoingMessage != null)
        { // It has been calculated before
            return upgoingMessage;
        }
        collectEvidenceInvocations++;
        // adds the prior potentials (only the probability potential) and evidence potentials
        // a.m. List<TablePotential> potentials = new ArrayList<> (priorPotentials);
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
            potentials.add(child.collectEvidence(storageLevel));
        }

        // The clique being treated is the root one if it has no separator
        boolean isRootClique = separatorVariables.size () == 0;

        // [a.m.] TablePotential collectedEvidence = null;
        List<TablePotential> collectedEvidence;

        // With the introduction of IDs, the potentials cannot just be multiplied
        //posteriorPotential = DiscretePotentialOperations.multiply (potentials);
        posteriorPotential = new ArrayList<>();

        // So, as we are using recursion, the following lines are the last steps of the calculation
        // of the potentials, but appear the first ones in the implementation
        // ϕCi = ϕCi * ϕs
        // The new probability potential is the multiplication of the potentials that are already calculated
        posteriorPotential.add(probabilityPotentialPosition, DiscretePotentialOperations.multiply(getPotentials(potentials,PotentialRole.CONDITIONAL_PROBABILITY))); //potentials
        // ψCi = ψCi + (ψs / ϕs)
        // In this case, the division comes already done (see below), so just the sum has to be performed
        posteriorPotential.add(utilityPotentialPosition, DiscretePotentialOperations.sum(getPotentials(potentials,PotentialRole.UTILITY))); //potentials


        // [a/m/]
        // upgoing message being adapted to include the utility...
        /*

        upgoingMessage = (isRootClique) ? posteriorPotential
                                       : DiscretePotentialOperations.marginalize (posteriorPotential,
                                                                                  separatorVariables);
		
        */

        upgoingMessage = new ArrayList<>();

        // @@@
        // artasom
        // [a.m.] 
        ////upgoingMessage.addAll (utilityPriorPotentials);

        // TODO: check next statement to armonize HuginForest & Strong Junction Tree in the same class
        // If there is no elimination order, we are not dealing with and
        // strong junction tree. if there is, we need to check if more than one chance variable is being eliminated
        // in which case, there is an order for the marginalization. Also, if there is any
        // Decision variable being eliminated, we have to maximalize by it.

        // Now, the first part of the calculations is performed

        // ϕs = ∑(Cj\s) ϕCj
        // ψs = ∑(Cj\s) ϕCj * ψCj
        // Where ∑ is a "marginalization operation" (jensen1994b). Summation if probability nodes and maximization function for decision nodes

        List<Variable> variablesBeingEliminated;
        List<Variable> variablesBeingEliminatedOrdered;
        List<Variable> variablesRemaining;

        TablePotential chanceMarginalizedMaximizedPotential;
        TablePotential utilityMarginalizedMaximizedPotential;

        List<GTablePotential<Choice>> gResult;
        String policy;

        // Todo: this will not fit merging SJT & HuginForest... It will be null or size 0 (HuginForest) and still need to come in...
        if (clusterForestVariableEliminationOrder != null) {
            if (clusterForestVariableEliminationOrder.size() > 0) {
                // First, we calculate the variables being eliminated in order
                variablesBeingEliminated = getVariables();
                // If it is not the root clique, the variables being removed are those that
                // do not appear int separator. Over this variables, the marginalization will be performed.
                if (!isRootClique) {
                    variablesBeingEliminated.removeAll(separatorVariables);
                }
                // Fist, we take the whole variable elimination order
                variablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                // The, we get the variables remaining (those not being eliminated)
                variablesRemaining.removeAll(variablesBeingEliminated);
                // Then, we take again the whole variable elimination order
                variablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                // And we remove the variables that remain, so we have the variables to be eliminated, in order
                variablesBeingEliminatedOrdered.removeAll(variablesRemaining);
                // So, at this point, we have the variables that must be marginalized and maximized,
                // and in order. So we can iterate over the lists, and depending on the nature of the
                // variable, it will be marginalized or maximized
                chanceMarginalizedMaximizedPotential = posteriorPotential.get(probabilityPotentialPosition);
                utilityMarginalizedMaximizedPotential = posteriorPotential.get(utilityPotentialPosition);
                // To re-assign the utility variable in the calculations, if lost
                Variable utilityVariable = posteriorPotential.get(utilityPotentialPosition).getUtilityVariable();
                // Initializing the variable that will store the maximization
                gResult = new ArrayList<>();

                // For the second operation
                // ψs = ∑(Cj\s) ϕCj * ψCj
                // we need the multiplication of both potentials
                // @@@
                // TODO: next lines are test
                auxiliaryPotentialsList = new ArrayList<>();
                if (chanceMarginalizedMaximizedPotential != null) {
                    auxiliaryPotentialsList.add(chanceMarginalizedMaximizedPotential);
                }
                if (utilityMarginalizedMaximizedPotential != null) {
                    auxiliaryPotentialsList.add(utilityMarginalizedMaximizedPotential);
                }
                // @@@
                utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.multiply(auxiliaryPotentialsList);

                // If the utility has lost its variable or its name has changed
                if (utilityMarginalizedMaximizedPotential.getUtilityVariable() == null ||
                        (utilityVariable != null && utilityVariable.getName().compareTo(utilityMarginalizedMaximizedPotential.getUtilityVariable().getName()) != 0)) {
                    // The name from the previous one is taken
                    utilityMarginalizedMaximizedPotential.setUtilityVariable(utilityVariable);
                }

                // We iterate over the variables that are to be eliminated, in order
                for (Variable variable : variablesBeingEliminatedOrdered) {
                    // Should it be a decision variable
                    if (clusterForestDecisionVariables.contains(variable)) {
                        // The chance potential has to be maximized,
                        chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, variable)[0];
                        // then the policy is calculated,
                        policy = getStrongJunctionTreePolicy(utilityMarginalizedMaximizedPotential,variable);
                        // and added to the strategy
                        this.clusterForest.addPolicyToStrategy(variable,policy);
                        // The same maximization operation is performed over the utility potential
                        utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, variable)[0];
                        // Policy
                        gResult.add((GTablePotential<Choice>) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, variable)[1]);
                    } else {
                        // If this branch of the code is reached, the variable is a chance node
                        // and therefore the operation is summation (marginalize in OpenMarkov)
                        chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, variable);
                        utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, variable);
                    }
                }
                // The upgoing message is composed of the calcualted potentials
                upgoingMessage.add(probabilityPotentialPosition, chanceMarginalizedMaximizedPotential);
                upgoingMessage.add(utilityPotentialPosition, utilityMarginalizedMaximizedPotential);

                // If we are not dealing with the root clique,
                // later on, in the recursive part of the algorithm, the following operation will be performed:
                // ψCi = ψCi + (ψs / ϕs)
                // For the recursion to work properly, we store now the second addend already calculated
                if (!isRootClique) {
                    upgoingMessage.set(utilityPotentialPosition, DiscretePotentialOperations.divide(utilityMarginalizedMaximizedPotential,
                            chanceMarginalizedMaximizedPotential));
                    // Should it happen that there was not utility potential in the potentials of the clique,
                    // some information of the new utility potential may be lost
                    // If the utility has lost its role (when there was not a utility present in the potentials)
                    if (upgoingMessage.get(utilityPotentialPosition).getPotentialRole() != PotentialRole.UTILITY) {
                        upgoingMessage.get(utilityPotentialPosition).setPotentialRole(PotentialRole.UTILITY);
                    }
                    // If the utility has lost its variable or its name has changed
                    if (upgoingMessage.get(utilityPotentialPosition).getUtilityVariable() == null ||
                            (utilityVariable != null &&
                                    utilityVariable.getName().
                                            compareTo(upgoingMessage.get(utilityPotentialPosition).
                                                    getUtilityVariable().getName()) != 0)) {
                        // The name from the previous one is taken
                        upgoingMessage.get(utilityPotentialPosition).setUtilityVariable(utilityVariable);
                    }
                    // If it is null and not previous name can be retrieved
                    else if (upgoingMessage.get(utilityPotentialPosition).getUtilityVariable() == null) {
                        upgoingMessage.get(utilityPotentialPosition).setUtilityVariable(new Variable("U"));
                    }
                }
                // If we are dealing with the root clique, we have to store global the utility
                else {
                    if (utilityMarginalizedMaximizedPotential.getValues()[0] == 0.0) {
                        System.out.println("0.0");
                        try {
                            int a = System.in.read();
                            System.out.println(a);
                        } catch (IOException e) {
                            e.printStackTrace();
                        }
                    }
                    this.clusterForest.setGlobalUtility(utilityMarginalizedMaximizedPotential);
                }
            }
        }
        // We are not dealing with decision or utilities
        else {
            upgoingMessage.add(utilityPotentialPosition, null);
        }
        // artasom
        // @@@
        collectedEvidence = upgoingMessage;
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

    /**
     * Calculates the marginalized multiplication of: <code>priorPotentials,
     * evidencePotentials</code> and the recursively collected evidence from
     * the children of this <code>ClusterOfVariables</code>.
     *
     * Explanation of the procedure of the collection of the evidence.
     * Assuming node Ci precedes Cj in the elimination order,
     * the absorption of the message of Cj by Ci node,
     * is done through a message passing through the separator S as follows:
     *
     * ϕs = ∑(Cj\s) ϕCj
     * ψs = ∑(Cj\s) ϕCj * ψCj
     * ∑ is marginalization operation. Summation in case of probability nodes and
     * maximization function if decision nodes are being treated
     *
     * Then, the message is absorbed by Ci like this
     * ϕCi = ϕCi * ϕs
     * ψCi = ψCi + (ψs / ϕs)
     *
     * @param storageLevel If its value is 2 the collected evidence is stored in
     *            the <code>posteriorPotential</code> without being marginalized
     *            <code>int</code>
     * @return The marginalized multiplication (<code>Potential</code>).
     */
    public List<TablePotential> collectEvidenceLIMIDs (StorageLevel storageLevel)
    // [a.m.] public TablePotential collectEvidence (StorageLevel storageLevel)
    {

        List<TablePotential> auxiliaryPotentialsList;

        if (upgoingMessage != null)
        { // It has been calculated before
            return upgoingMessage;
        }
        collectEvidenceInvocations++;
        // adds the prior potentials (only the probability potential) and evidence potentials
        // a.m. List<TablePotential> potentials = new ArrayList<> (priorPotentials);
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
            potentials.add(child.collectEvidence(storageLevel));
        }

        // The clique being treated is the root one if it has no separator
        boolean isRootClique = separatorVariables.size () == 0;

        // [a.m.] TablePotential collectedEvidence = null;
        List<TablePotential> collectedEvidence;

        // With the introduction of IDs, the potentials cannot just be multiplied
        //posteriorPotential = DiscretePotentialOperations.multiply (potentials);
        posteriorPotential = new ArrayList<>();

        // So, as we are using recursion, the following lines are the last steps of the calculation
        // of the potentials, but appear the first ones in the implementation
        // ϕCi = ϕCi * ϕs
        // The new probability potential is the multiplication of the potentials that are already calculated
        posteriorPotential.add(probabilityPotentialPosition, DiscretePotentialOperations.multiply(getPotentials(potentials,PotentialRole.CONDITIONAL_PROBABILITY))); //potentials
        // ψCi = ψCi + (ψs / ϕs)
        // In this case, the division comes already done (see below), so just the sum has to be performed
        posteriorPotential.add(utilityPotentialPosition, DiscretePotentialOperations.sum(getPotentials(potentials,PotentialRole.UTILITY))); //potentials


        // [a/m/]
        // upgoing message being adapted to include the utility...
        /*

        upgoingMessage = (isRootClique) ? posteriorPotential
                                       : DiscretePotentialOperations.marginalize (posteriorPotential,
                                                                                  separatorVariables);

        */

        upgoingMessage = new ArrayList<>();

        // @@@
        // artasom
        // [a.m.]
        ////upgoingMessage.addAll (utilityPriorPotentials);

        // TODO: check next statement to armonize HuginForest & Strong Junction Tree in the same class
        // If there is no elimination order, we are not dealing with and
        // strong junction tree. if there is, we need to check if more than one chance variable is being eliminated
        // in which case, there is an order for the marginalization. Also, if there is any
        // Decision variable being eliminated, we have to maximalize by it.

        // Now, the first part of the calculations is performed

        // ϕs = ∑(Cj\s) ϕCj
        // ψs = ∑(Cj\s) ϕCj * ψCj
        // Where ∑ is a "marginalization operation" (jensen1994b). Summation if probability nodes and maximization function for decision nodes

        List<Variable> variablesBeingEliminated;
        List<Variable> variablesBeingEliminatedOrdered;
        List<Variable> variablesRemaining;

        TablePotential chanceMarginalizedMaximizedPotential;
        TablePotential utilityMarginalizedMaximizedPotential;

        List<GTablePotential<Choice>> gResult;
        String policy;

        // Todo: this will not fit merging SJT & HuginForest... It will be null or size 0 (HuginForest) and still need to come in...
        if (clusterForestVariableEliminationOrder != null) {
            if (clusterForestVariableEliminationOrder.size() > 0) {
                // First, we calculate the variables being eliminated in order
                variablesBeingEliminated = getVariables();
                // If it is not the root clique, the variables being removed are those that
                // do not appear int separator. Over this variables, the marginalization will be performed.
                if (!isRootClique) {
                    variablesBeingEliminated.removeAll(separatorVariables);
                }
                // Fist, we take the whole variable elimination order
                variablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                // The, we get the variables remaining (those not being eliminated)
                variablesRemaining.removeAll(variablesBeingEliminated);
                // Then, we take again the whole variable elimination order
                variablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                // And we remove the variables that remain, so we have the variables to be eliminated, in order
                variablesBeingEliminatedOrdered.removeAll(variablesRemaining);
                // So, at this point, we have the variables that must be marginalized and maximized,
                // and in order. So we can iterate over the lists, and depending on the nature of the
                // variable, it will be marginalized or maximized
                chanceMarginalizedMaximizedPotential = posteriorPotential.get(probabilityPotentialPosition);
                utilityMarginalizedMaximizedPotential = posteriorPotential.get(utilityPotentialPosition);
                // To re-assign the utility variable in the calculations, if lost
                Variable utilityVariable = posteriorPotential.get(utilityPotentialPosition).getUtilityVariable();
                // Initializing the variable that will store the maximization
                gResult = new ArrayList<>();

                // For the second operation
                // ψs = ∑(Cj\s) ϕCj * ψCj
                // we need the multiplication of both potentials
                // @@@
                // TODO: next lines are test
                auxiliaryPotentialsList = new ArrayList<>();
                if (chanceMarginalizedMaximizedPotential != null) {
                    auxiliaryPotentialsList.add(chanceMarginalizedMaximizedPotential);
                }
                if (utilityMarginalizedMaximizedPotential != null) {
                    auxiliaryPotentialsList.add(utilityMarginalizedMaximizedPotential);
                }
                // @@@
                utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.multiply(auxiliaryPotentialsList);

                // If the utility has lost its variable or its name has changed
                if (utilityMarginalizedMaximizedPotential.getUtilityVariable() == null ||
                        (utilityVariable != null && utilityVariable.getName().compareTo(utilityMarginalizedMaximizedPotential.getUtilityVariable().getName()) != 0)) {
                    // The name from the previous one is taken
                    utilityMarginalizedMaximizedPotential.setUtilityVariable(utilityVariable);
                }

                // We iterate over the variables that are to be eliminated, in order
                for (Variable variable : variablesBeingEliminatedOrdered) {
                    // Should it be a decision variable
                    if (clusterForestDecisionVariables.contains(variable)) {
                        // The chance potential has to be maximized,
                        chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, variable)[0];
                        // then the policy is calculated,
                        policy = getStrongJunctionTreePolicy(utilityMarginalizedMaximizedPotential,variable);
                        // and added to the strategy
                        this.clusterForest.addPolicyToStrategy(variable,policy);
                        // The same maximization operation is performed over the utility potential
                        utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, variable)[0];
                        // Policy
                        gResult.add((GTablePotential<Choice>) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, variable)[1]);
                    } else {
                        // If this branch of the code is reached, the variable is a chance node
                        // and therefore the operation is summation (marginalize in OpenMarkov)
                        chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, variable);
                        utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, variable);
                    }
                }
                // The upgoing message is composed of the calculated potentials
                upgoingMessage.add(probabilityPotentialPosition, chanceMarginalizedMaximizedPotential);
                upgoingMessage.add(utilityPotentialPosition, utilityMarginalizedMaximizedPotential);

                // If we are not dealing with the root clique,
                // later on, in the recursive part of the algorithm, the following operation will be performed:
                // ψCi = ψCi + (ψs / ϕs)
                // For the recursion to work properly, we store now the second addend already calculated
                if (!isRootClique) {
                    upgoingMessage.set(utilityPotentialPosition, DiscretePotentialOperations.divide(utilityMarginalizedMaximizedPotential,
                            chanceMarginalizedMaximizedPotential));
                    // Should it happen that there was not utility potential in the potentials of the clique,
                    // some information of the new utility potential may be lost
                    // If the utility has lost its role (when there was not a utility present in the potentials)
                    if (upgoingMessage.get(utilityPotentialPosition).getPotentialRole() != PotentialRole.UTILITY) {
                        upgoingMessage.get(utilityPotentialPosition).setPotentialRole(PotentialRole.UTILITY);
                    }
                    // If the utility has lost its variable or its name has changed
                    if (upgoingMessage.get(utilityPotentialPosition).getUtilityVariable() == null ||
                            (utilityVariable != null &&
                                    utilityVariable.getName().
                                            compareTo(upgoingMessage.get(utilityPotentialPosition).
                                                    getUtilityVariable().getName()) != 0)) {
                        // The name from the previous one is taken
                        upgoingMessage.get(utilityPotentialPosition).setUtilityVariable(utilityVariable);
                    }
                    // If it is null and not previous name can be retrieved
                    else if (upgoingMessage.get(utilityPotentialPosition).getUtilityVariable() == null) {
                        upgoingMessage.get(utilityPotentialPosition).setUtilityVariable(new Variable("U"));
                    }
                }
                // If we are dealing with the root clique, we have to store global the utility
                else {
                    if (utilityMarginalizedMaximizedPotential.getValues()[0] == 0.0) {
                        System.out.println("0.0");
                        try {
                            int a = System.in.read();
                            System.out.println(a);
                        } catch (IOException e) {
                            e.printStackTrace();
                        }
                    }
                    this.clusterForest.setGlobalUtility(utilityMarginalizedMaximizedPotential);
                }
            }
        }
        // We are not dealing with decision or utilities
        else {
            upgoingMessage.add(utilityPotentialPosition, null);
        }
        // artasom
        // @@@
        collectedEvidence = upgoingMessage;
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

    /**
     * @param utilityPotential The utility potentials already summed up
     * @param variable (decision that is being eliminated)
     * @return A string with the decision and the value that maximizes the decision that is being removed in the ProbNet
     */
    private String getStrongJunctionTreePolicy(TablePotential utilityPotential, Variable variable) {

        List<Variable> variables;
        int[] configuration;
        double[] values;
        double maxValue;
        int maxValuePos;
        int variablePos; // Position of the variable in the potential
        String policy = null;


        // If the potential of the utility is null is because this decision variable
        // has already an imposed policy
        // Or it can be the last variable, so the utility will not be null
        if (utilityPotential != null && utilityPotential.getVariables().contains(variable)) {
            variables = utilityPotential.getVariables();
            variablePos = variables.indexOf(variable);

            values = utilityPotential.getValues();

            maxValue = values[0];
            maxValuePos = 0;

            // Finding the position of the maximum utility
            for (int iValues = 1; iValues<values.length ; iValues++) {
                if (values[iValues] > maxValue) {
                    maxValue = values[iValues];
                    maxValuePos = iValues;
                }
            }

            configuration = utilityPotential.getConfiguration(maxValuePos);

            //policy = variable.getName() + "=" + variable.getStateName(configuration[variablePos]);
            policy = variable.getStateName(configuration[variablePos]);
        }

        return policy;


    }

    List<TablePotential> getPotentials (List<List<TablePotential>> listOfPotentials, PotentialRole potentialRole) {
        List<TablePotential> potentialsByRole = new ArrayList<>();
/*
        int position;
        if (potentialRole == PotentialRole.UTILITY) {
            position = utilityPotentialPosition;
        }
        else {
            position = probabilityPotentialPosition;
        }

        for (List<TablePotential> listOfPotential : listOfPotentials) {
            // If the potential does not exist, it is because it is a null potential
            if (listOfPotential.size() > position) {
                potentialsByRole.add(listOfPotential.get(position));
            }

        */
        for (List<TablePotential> listOfPotential : listOfPotentials) {
            for (TablePotential potential : listOfPotential) {
                if (potential.getPotentialRole() == potentialRole) {
                    potentialsByRole.add(potential);
                }
            }
        }

        return potentialsByRole;
    }

    /**
     * Sends a message to each child. The message is the multiplication of:
     * <code>priorPotentials, evidencePotentials</code> and the upgoing messages
     * from its other children
     * @param storageLevel The level of storage: no storage, medium or full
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
        List<ClusterOfVariables> otherChildren;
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
        List<ClusterOfVariables> otherChildren;
        List<TablePotential> potentials = new ArrayList<TablePotential> ();
        if (intermediateProduct != null)
        {
            potentials.add (intermediateProduct);
        }
        otherChildren = new ArrayList<> ();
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
     * */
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
     * Multiplies, multiplies and marginalizes or sums the priorPotentials and replaces them with the result.
     *
     * It does the same recursively in its children
     *
     * In jensen1994b/nilsson2000 it is stated that those cliques with no variables assigned to them,
     * the probability potentials are unit/vacuous functions.
     * And for cliques with no utility functions assigned to them, the utility potential is a null/neutral function.
     * In OpenMarkov, later will be treated only those
     * potentials that appear in each clique, so no need to perform this operations here.
     *
     * As it may happen that a clique may have not both utilities, in this step the position
     * of the potentials is not used.
     *
     * LIMIDs
     * The initialization proposed in nilsson2000 is the same as the one done in OpenMarkov in the construction
     * of the tree for the other types of networks . This is, the conditional probability function of each chance node
     * is assigned to one clique that contains fa(chance_node). And the utility function of every utility node
     * is assigned to one clique that contains pa(utility_node).
     * So, essentially, this point of the inference process is shared with other algorithms.
     *
     */
    /*
    TODO: study if the potentials should be HashMaps with the key being "Type of potential" and the value the potential
     */
    public void compilePriorPotentials ()
    {

        // @@@
        // artasom
        // First, the utility potentials are extracted from the prior potentials
        List<TablePotential> utilityPriorPotentials = new ArrayList<>();
        for (TablePotential priorPotential : priorPotentials) {
            if (priorPotential.getPotentialRole() == PotentialRole.UTILITY) {
                utilityPriorPotentials.add(priorPotential);
            }
        }
        // And then are removed from these
        priorPotentials.removeAll(utilityPriorPotentials);
        // artasom
        // @@@

        // Now, we deal with the chance potentials, if any
        if (priorPotentials.size () > 1) {
            // If there are no variables in the separator
            if (separatorVariables.size() == 0) { // root clique, without separator
                // and if there are any prior potentials
                // (in this step there can be only chance potentials), they are multiplied
                TablePotential priorPotential = DiscretePotentialOperations.multiply(priorPotentials);
                priorPotentials.clear();
                // And added to the prior potentials
                priorPotentials.add(priorPotential);

            } else { // no root clique, with separator
                // The chance potentials, apart from being multiplied, are marginalized
                TablePotential priorPotential = DiscretePotentialOperations.multiplyAndMarginalize(priorPotentials,
                        getVariables());
                priorPotentials.clear();
                // And stored back in the prior potentials
                priorPotentials.add(priorPotential);
            }
        }

        // @@@
        // artasom
        // And now we have to deal with the utilities, if there is any
        if (utilityPriorPotentials.size() > 0) {
            // in which case, they will be summed,
            TablePotential utilityPriorPotential = DiscretePotentialOperations.sum(utilityPriorPotentials);
            // and stored in the prior potentials
            priorPotentials.add(utilityPriorPotential);
        }
        // artasom
        // @@@

        // recursive call
        List<ClusterOfVariables> children = getChildren ();
        for (ClusterOfVariables child : children)
        {
            child.compilePriorPotentials ();
        }
    }

    /** @param potential <code>Potential</code>. */
    protected void setDowngoingPotential (TablePotential potential)
    {
        // [a.m.] downgoingMessage = potential;
        downgoingMessage.add(potential);
    }

    /** Overrides <code>toString</code> method. Mainly for test purposes. */
    public String toString ()
    {
        StringBuilder out = new StringBuilder(name);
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
            out.append((separatorVariables.size() == 1) ? "Separator" : "Separators").append(": {");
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
            out.append("Prior potentials (").append(priorPotentials.size()).append("): ");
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
            out.append("Evidence potentials (").append(evidencePotentials.size()).append("): ");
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

}
