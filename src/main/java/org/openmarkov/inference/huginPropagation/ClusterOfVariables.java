/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.core.model.network.potential.operation.PotentialOperations;
import org.openmarkov.inference.huginPropagation.ClusterPropagation.StorageLevel;

import java.util.HashMap;
import java.util.List;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.HashSet;
import java.util.Set;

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

    // Message from other nodes (for LIMIDs)
    // readapting for LIMIDs protected List<TablePotential>            previousMessage              = null;
    HashMap<ClusterOfVariables, List<List<TablePotential>>> previousMessage = new HashMap<>();

    private ClusterForest clusterForest = null;

    private List<Variable> clusterForestDecisionVariables = null;
    private List<Variable> clusterForestVariableEliminationOrder = null;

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

        // @@@ Profiling - artasom master thesis
        //acProfiling = new ACProfiling("StrongJunctionTree",this.clusterForest.);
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

    /** @return <code>ArrayList</code> of <code>ClusterOfVariables</code> */
    public List<ClusterOfVariables> getSiblings ()
    {
        return  clusterForest.getSiblings(this);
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
     *
     * @param networkType The type of the network to choose which trail has to be followed
     *
     * @param previousClique With the introduction of the LIMIDs, the networks are went through not only
     *                       in an upwards manner following the links because the root changes during the
     *                       inference and it can receive messages from children or parent. So we need to know which is
     *                       the other clique in that is participating in the message exchange, in order to
     *                       know if it is parent or son of the other cliques, and which separator to use.
     *
     *
     * @return The marginalized multiplication (<code>Potential</code>).
     *
     * This, basically, in two steps, are the same operations requested in nilsson2000 to be performed:
     *
     * combination of two potentials:
     * πW1 ⊗ πW2 = (Pw1*Pw2,Uw1+Uw2)
     *
     * The marginalization of potential W over W1:
     * π(w↓w1) = [(∑(Cw\w1)Pw,(∑(Cw\w1)Pw*Uw / ∑(Cw\w1)Pw)]
     *
     * Actually, in nilsson2000 they show the operations in only one step, and they do not specify which
     * are the operations performed in the mailbox (read, in the separators)
     */
    public List<TablePotential> collectEvidence(StorageLevel storageLevel,
                                                String networkType,
                                                ClusterOfVariables previousClique)
    // [a.m.] public TablePotential collectEvidence (StorageLevel storageLevel)
    {

        List<TablePotential> auxiliaryPotentialsList;
        List<Variable> cliqueSeparator;

        if (upgoingMessage != null)
        { // It has been calculated before
            return upgoingMessage;
        }
        collectEvidenceInvocations++;
        // adds the prior potentials (only the probability potential) and evidence potentials
        // a.m. List<TablePotential> potentials = new ArrayList<> (priorPotentials);
        // a.m. for LIMIDs List<List<TablePotential>> potentials = new ArrayList<> ();
        HashMap<ClusterOfVariables, List<List<TablePotential>>> potentials = new HashMap<>();

        //potentials.add(priorPotentials);
        if (!potentials.containsKey(this)) {
            potentials.put(this, Arrays.asList(priorPotentials));
        } else {
            List<List<TablePotential>> cliquePotentials = potentials.get(this);
            cliquePotentials.add(priorPotentials);
            potentials.put(this, cliquePotentials);
        }

        /*
        for (Potential pot:evidencePotentials){
        	potentials.add((TablePotential)pot);
        }
        */

        List<TablePotential> potList;
        List<List<TablePotential>> evidencePotentialsLists = new ArrayList<> ();
        // Evidence potentials can be only chance potential
        for (Potential pot:evidencePotentials){
            potList = new ArrayList<>();
            potList.add(probabilityPotentialPosition,(TablePotential)pot);
            potList.add(utilityPotentialPosition, null);
            //potentials.add(potList);
            evidencePotentialsLists.add(potList);
        }

        if (evidencePotentialsLists.size() > 0) {
            List<List<TablePotential>> cliquePotentials = potentials.get(this);
            for (List<TablePotential> evidencePotentialList : evidencePotentialsLists) {
                cliquePotentials.add(evidencePotentialList);
            }
            potentials.put(this, cliquePotentials);
        }


        List<ClusterOfVariables> trail = new ArrayList<>();

        boolean isLIMID = networkType.compareTo("LIMID") == 0;

        switch (networkType) {
            /*
            In the case of BayesianNetwork and InfluenceDiagram, we are following the regular links
            of the tree, and therefore, as we start with a real root in the tree, just following
            its children and the children of them we can achieve the desired result.
            In other words, recursively invokes collectEvidence on its children and add the collected potentials
             */
            case "BayesianNetwork":
            case "InfluenceDiagram":
                trail = getChildren();
                break;
            /*
            When facing the LIMID version of an ID, the situation is different. In the tree proposed in nilsson2000
            the tree is not directed because the roots will be, in as many consecutive steps as decisions are
            in the LIMID, nodes that contain fa(root_decision_node). So, as it seemed rather less
            time consuming than copying the whole tree again, and redirecting all the links for each decision,
            the iterative process for LIMIDs is not the same. Here, as the "root" can have parents and children,
            all of them will be followed, unless already visited. And for each children and parent, the same
            situation will follow, all their parents and children will be visited.
            In other words, recursively invokes collectEvidence on its children and parents
            and add the collected potentials.
            The case base has three ways to be reached.
                1. Either a trail ends if there are no children or parents or there are but they have already
                   been visited,
                2. or a trail is blocked and no longer went through if on it there is a node that is neighbour C
                   of the root R and their intersection is a subset of pa(root_decision_node),
                3. or if we have reached a previous root; in this case, this node will be the last to be
                   considered on this trail.
             */
            case "LIMID":
                // Base cases. In the event of any of them, the trail is blocked (it will an empty list).
                // All the case bases numbers 1 to  3 will be actually a part of the trail search in the method
                // getLIMIDtrail()
                if (!clusterForest.getAlgorithmRefinementLIMD()) {
                    trail = getLIMIDtrail();
                } else {
                    trail = getLIMIDtrailRefinedAlgorithm();
                }
                // And the clique itself is added to the list of visited cliques
                clusterForest.addVisitedClique(this);
                break;

        }

        // recursively invokes collectEvidence on its children
        // and add the collected potentials
        for (ClusterOfVariables clique : trail) //child : getChildren ())
        {
            // if the clique that is going to be visited is a children
            //potentials.add(clique.collectEvidence(storageLevel,networkType,this));
            if (!potentials.containsKey(clique)) {
                potentials.put(clique, Arrays.asList(clique.collectEvidence(storageLevel,networkType,this)));
            } else {
                List<List<TablePotential>> cliquePotentials = potentials.get(this);
                cliquePotentials.add(clique.collectEvidence(storageLevel,networkType,this));
                potentials.put(this, cliquePotentials);
            }
        }

        // Update probNet size. At this point, potentials already includes the prior potentials
        // (but they need to be taking in count, because they cannot be deleted)
        // and it includes all the messages coming from other cliques.
        // Each clique contains also its own previous messages
        if (clusterForest.getMeasureSize()) {
            clusterForest.updateMaxClusterForestSize(this.getName(),potentials);
        }

        // For the LIMIDs. If it is not the first decision, and the path was already calculated
        // there might be some previousMessages to be deleted.
        if (!clusterForest.getIsFirstDecision() && clusterForest.isPathCalculated()) {
            List<ClusterOfVariables> keysToBeDeleted = clusterForest.getPreviousMessageToBeDeleted(this);
            if (keysToBeDeleted != null) {
                for (ClusterOfVariables keyToBeDeleted : keysToBeDeleted) {
                    previousMessage.remove(keyToBeDeleted);
                }
            }
        }

        // The clique being treated is the root one if it has no separator
        boolean isRootClique;

        // System.out.println("This clique name: " + this.getName());

        /*
        With the introduction of the LIMIDs, the networks are went through not only
        in an upwards manner following the links because the root changes during the inference
        and it can receive messages from children or parent.
        */
        // We always set the cliqueSeparator to the one of the present clique
        cliqueSeparator = new ArrayList<>(separatorVariables);
        // And if the following conditions are met, it is changed:
        // If we are dealing with a LIMID, the separator will be the one of the node that is the child
        // in the original network. Even if we are dealingwith the root, this calculation is done,
        // as it will not be taken in count.
        // In other words, if the clique is parent of the previous one from where the message comes,
        // the separator is the child's one
        if (previousClique != null & isLIMID && getChildren().contains(previousClique)) {
            cliqueSeparator = new ArrayList<>(previousClique.getSeparatorVariables());
        }

        if (!isLIMID) {
            isRootClique = cliqueSeparator.size() == 0;
        }
        else {
            isRootClique = clusterForest.getDecisionRootBeingTreated().getName().compareTo(this.getName()) == 0;
        }

        // [a.m.] TablePotential collectedEvidence = null;
        List<TablePotential> collectedEvidence;

        // So, as we are using recursion, the following lines are the last steps of the calculation
        // of the potentials, but appear the first ones in the implementation
        // ϕCi = ϕCi * ϕs
        // The new probability potential is the multiplication of the potentials that are already calculated

        //List<TablePotential> chanceRolePotentials = getPotentials(potentials.get(this), PotentialRole.CONDITIONAL_PROBABILITY);
        //List<TablePotential> utiltiyRolePotentials = getPotentials(potentials.get(this), PotentialRole.UTILITY);

        // If this is a LIMID, but not the first root in the sequence,
        // we have to combine the previous potentials with its posterior potentials. So we have to remove
        // the potentials before the are removed...

        List<TablePotential> chanceRolePotentials = new ArrayList<>();
        List<TablePotential> utiltiyRolePotentials = new ArrayList<>();

        if (isLIMID && !clusterForest.getIsFirstDecision()) { //isRootClique &&
            List<List<TablePotential>> previousMessagePotentials;
            for (ClusterOfVariables potentialsKey : previousMessage.keySet()) {
                previousMessagePotentials = previousMessage.get(potentialsKey);
                if (previousMessagePotentials != null) {
                    if (!previousMessagePotentials.isEmpty()) {
                        //List<TablePotential> posteriorPotentials = getPotentials(Arrays.asList(previousMessage), PotentialRole.CONDITIONAL_PROBABILITY);
                        List<TablePotential> posteriorPotentials = getPotentials(previousMessagePotentials, PotentialRole.CONDITIONAL_PROBABILITY);
                        if (posteriorPotentials.isEmpty()) {
                            posteriorPotentials = null;
                        }
                        if (posteriorPotentials != null && chanceRolePotentials != null) {
                            chanceRolePotentials.addAll(posteriorPotentials);
                        }
                        //posteriorPotentials = getPotentials(Arrays.asList(previousMessage), PotentialRole.UTILITY);
                        posteriorPotentials = getPotentials(previousMessagePotentials, PotentialRole.UTILITY);
                        if (posteriorPotentials.isEmpty()) {
                            posteriorPotentials = null;
                        }
                        if (posteriorPotentials != null && utiltiyRolePotentials != null) {
                            utiltiyRolePotentials.addAll(posteriorPotentials);
                        }
                    }
                }
            }
        }

        boolean fillPreviousMessages = isLIMID; // && previousMessage.isEmpty();

        for (ClusterOfVariables potentialsKey : potentials.keySet()) {
            chanceRolePotentials.addAll(getPotentials(potentials.get(potentialsKey), PotentialRole.CONDITIONAL_PROBABILITY));
            utiltiyRolePotentials.addAll(getPotentials(potentials.get(potentialsKey), PotentialRole.UTILITY));
            // For the LIMIDs, to retain the messages received from the neighbours
            if (fillPreviousMessages) {
                //previousMessage = new ArrayList<>();
/*                if (chanceRolePotentials != null) {
                    previousMessage.addAll(chanceRolePotentials);
                }
                if (utiltiyRolePotentials != null) {
                    previousMessage.addAll(utiltiyRolePotentials);
                }
                                previousMessage.removeAll(this.priorPotentials);
                */
                if ((potentialsKey.getName().compareTo(this.getName()) != 0) &&
                        !previousMessage.containsKey(potentialsKey)) {
                    previousMessage.put(potentialsKey, potentials.get(potentialsKey));
                }
            }
        }

        if (chanceRolePotentials.isEmpty()) {
            chanceRolePotentials = null;
        }

        if (utiltiyRolePotentials.isEmpty()) {
            utiltiyRolePotentials = null;
        }



        // With the introduction of IDs, the potentials cannot just be multiplied
        //posteriorPotential = DiscretePotentialOperations.multiply (potentials);
        posteriorPotential = new ArrayList<>();

        if (chanceRolePotentials != null) {
            posteriorPotential.add(probabilityPotentialPosition, DiscretePotentialOperations.multiply(chanceRolePotentials)); //potentials
        } else {
            posteriorPotential.add(probabilityPotentialPosition,null);
        }
        // ψCi = ψCi + (ψs / ϕs)
        // In this case, the division comes already done (see below), so just the sum has to be performed
        if (utiltiyRolePotentials != null) {
            posteriorPotential.add(utilityPotentialPosition, DiscretePotentialOperations.sum(utiltiyRolePotentials)); //potentials
        } else {
            posteriorPotential.add(utilityPotentialPosition,null);
        }


        // [a/m/]
        // upgoing message being adapted to include the utility...
        /*

        upgoingMessage = (isRootClique) ? posteriorPotential
                                       : DiscretePotentialOperations.marginalize (posteriorPotential,
                                                                                  cliqueSeparator);
		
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

        Variable decision = clusterForest.getDecisionRootBeingTreatedVariable();

        TablePotential chanceMarginalizedMaximizedPotential;
        TablePotential utilityMarginalizedMaximizedPotential;

        String policy;

        // Todo: this will not fit merging SJT & HuginForest... It will be null or size 0 (HuginForest) and still need to come in...
        if (clusterForestVariableEliminationOrder != null) {
            if (clusterForestVariableEliminationOrder.size() > 0) {
                // First, we calculate the variables being eliminated in order
                variablesBeingEliminated = getVariables();
                // If it is not the root clique, the variables being removed are those that
                // do not appear int separator. Over this variables, the marginalization will be performed.
                if (!isRootClique) {
                    variablesBeingEliminated.removeAll(cliqueSeparator);
                }
                // Fist, we take the whole variable elimination order
                variablesRemaining = new ArrayList<>(clusterForestVariableEliminationOrder);
                // Then, we get the variables remaining (those not being eliminated)
                variablesRemaining.removeAll(variablesBeingEliminated);
                // Then, we take again the whole variable elimination order
                variablesBeingEliminatedOrdered = new ArrayList<>(clusterForestVariableEliminationOrder);
                // And we remove the variables that remain, so we have the variables to be eliminated, in order
                variablesBeingEliminatedOrdered.removeAll(variablesRemaining);
                // If the network is the LIMID version of an ID and we are dealing with the "root",
                // the computation will be focused on marginalizing over the family of the decision acting as root;
                // so the variables being eliminated are all but the family of the decision acting as root.
                // In the case of LIMIDs, the order of elimination is not important, so we take the same order as
                // in other cases, to keep the code simpler
                if (isLIMID && isRootClique) {
                    variablesBeingEliminatedOrdered.removeAll(clusterForest.getDecisionRootBeingTreatedFamily());
                }
                // So, at this point, we have the variables that must be marginalized and maximized,
                // and in order -if necessary. So we can iterate over the lists, and depending on the nature of the
                // variable, it will be marginalized or maximized
                chanceMarginalizedMaximizedPotential = posteriorPotential.get(probabilityPotentialPosition);
                utilityMarginalizedMaximizedPotential = posteriorPotential.get(utilityPotentialPosition);
                // To re-assign the utility variable in the calculations, if lost
                // (TODO: eliminate) checkUtilityVariable(posteriorPotential.get(utilityPotentialPosition));
                Variable utilityVariable = null;
                if (posteriorPotential.get(utilityPotentialPosition) != null) {
                    utilityVariable = posteriorPotential.get(utilityPotentialPosition).getUtilityVariable();
                }
                // For the second operation
                // ψs = ∑(Cj\s) ϕCj * ψCj
                // we need the multiplication of both potentials
                auxiliaryPotentialsList = new ArrayList<>();
                if (chanceMarginalizedMaximizedPotential != null) {
                    auxiliaryPotentialsList.add(chanceMarginalizedMaximizedPotential);
                }
                if (utilityMarginalizedMaximizedPotential != null) {
                    auxiliaryPotentialsList.add(utilityMarginalizedMaximizedPotential);
                    utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.multiply(auxiliaryPotentialsList);
                } else {
                    utilityMarginalizedMaximizedPotential = null;
                }
                // If the utility has lost its variable or its name has changed
                if (utilityMarginalizedMaximizedPotential != null) {
                    checkUtilityVariable(utilityMarginalizedMaximizedPotential, utilityVariable);
                }
                // We iterate over the variables that are to be eliminated, in order
                for (Variable variable : variablesBeingEliminatedOrdered) {
                    boolean isDecision = clusterForestDecisionVariables.contains(variable) &&
                            !clusterForest.getDecisionRootAlredyTreatedVariable().contains(variable);
                    // Should it be a decision variable
                    // TODO: check. Decision has become chance...
                    if (isDecision) {
                        // The chance potential has to be maximized,
                        // if it exists (if it is not a dummy potential)
                        if (chanceMarginalizedMaximizedPotential != null) {
                            chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(chanceMarginalizedMaximizedPotential, variable)[0];
                        }
                        // TODO: if we are not dealing with a LIMID, the the policy as calculated if the
                        // clique holding the policiy is the closes to the root, it may be the root itself
                        if (!isLIMID && variableClosestToRoot(variable)) {
                            // the policy is calculated,
                            policy = getStrongJunctionTreePolicy(utilityMarginalizedMaximizedPotential, variable);
                            // and added to the strategy
                            this.clusterForest.addPolicyToStrategy(variable, policy);
                        }
                        // The same maximization operation is performed over the utility potential
                        if (utilityMarginalizedMaximizedPotential != null) {
                            utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, variable)[0];
                        }
                        // TODO: to remove. Just some policy checking
                        // gResult.add((GTablePotential<Choice>) DiscretePotentialOperations.maximize(utilityMarginalizedMaximizedPotential, variable)[1]);
                    } else {
                        // If this branch of the code is reached, the variable is a chance node
                        // and therefore the operation is summation (marginalize in OpenMarkov)
                        if (chanceMarginalizedMaximizedPotential != null) {
                            chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(chanceMarginalizedMaximizedPotential, variable);
                        }
                        if (utilityMarginalizedMaximizedPotential != null) {
                            utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.marginalize(utilityMarginalizedMaximizedPotential, variable);
                        }
                    }
                }
                /*
                If the network type is the LIMID version of the ID and we are dealing with the root clique,
                the are some computations to be done. Specifically, steps #3 and #4 of nilsson2000, pg. 442
                To compute completely the marginalization π*_fa(d), the utility part of the potential needs
                one division that is not necessary at this point for other kinds of networks. This step,
                actually, is done later: (ψs / ϕs). But it is done if it is not a root clique. In the case of
                the network being a LIMID version of an ID,
                we need it done also in the case of root cliques.
                But it is avoidable. The reason is just because the operations can be simplified.
                To calculate the contraction of the clique, the calculation is:
                cont(π) = Pw * Uw
                To calculate the marginanized Uw we are dividing the previous calculation of the utility part
                of the clique potential by the probability part of it. And then, to calculate the contraction,
                we are again multiplying by the same potential. So, basically, to calculate the
                contraction we need to do, taking it from the marginalization:
                cont(π) = (sum(W\W1) Pw) * (sum(W\W1) Uw*Pw/ sum(W\W1) Pw) = sum(W\W1) Uw*Pw
                And this calculation is the calculation already made in the utility part of the potential of
                the clique.
                So the calculation the contraction C_fa(d) that is calculated in (step #3) in nilsson2000, pg 442,
                is not necessary and can be avoided.
                */
                if (isLIMID && isRootClique) {
                    TablePotential rootContraction;
                    // If the utility has lost its variable or its name has changed
                    if (utilityMarginalizedMaximizedPotential != null) {
                        checkUtilityVariable(utilityMarginalizedMaximizedPotential, utilityVariable);
                        // cont(π) = (sum(W\W1) Pw) * (sum(W\W1) Uw*Pw/ sum(W\W1) Pw) = sum(W\W1) Uw*Pw
                        // This is the value that came from the previous lines of code
                        rootContraction = new TablePotential(utilityMarginalizedMaximizedPotential);
                        checkUtilityVariable(rootContraction, utilityVariable);
                        // Finally, we face the optimization (step #4). For which first we retrieve decision parents
                        List<Variable> decisionParents = new ArrayList<>(clusterForest.getDecisionRootBeingTreatedFamily());
                        decisionParents.remove(clusterForest.getDecisionRootBeingTreatedVariable());
                        // and then for each one of them, we look for the best configuration
                        TablePotential[] decisionPolicyAsPotential;
                        // TODO: test we do this just if it the last decision...
                        if (clusterForest.getIsLastDecision()) {
                            // We calculate de decision policy as a potential
                            // and the maximization of the utility probability
                            decisionPolicyAsPotential = DiscretePotentialOperations.
                                    multiplyAndMaximizeUniformly(Arrays.asList(rootContraction), decision);
                            for (Variable decisionParent : decisionParents) {
                                // The utility has to be updated accordingly to the first part of what the
                                // method has returned. The utility will be indeed the new "rootContraction" potential
                                // if the decision has more than one parent.
                                // Also the chance probability has to be updated.
                                if (clusterForestDecisionVariables.contains(decisionParent)) {
                                    chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.
                                            maximize(chanceMarginalizedMaximizedPotential, decisionParent)[0];
                                    utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.
                                            maximize(decisionPolicyAsPotential[0], decisionParent)[0];
                                } else {
                                    chanceMarginalizedMaximizedPotential = DiscretePotentialOperations.
                                            marginalize(chanceMarginalizedMaximizedPotential, decisionParent);
                                    utilityMarginalizedMaximizedPotential = DiscretePotentialOperations.
                                            marginalize(decisionPolicyAsPotential[0], decisionParent);
                                }
                                // If we have more than one parent, the utility maximized/marginalized in the last steps,
                                // will act as "rootContract" for the following iteration
                                rootContraction = new TablePotential(utilityMarginalizedMaximizedPotential);
                                // The variable could be lost
                                checkUtilityVariable(rootContraction, utilityVariable);
                                // The decision policy as potential is updated
                                decisionPolicyAsPotential = DiscretePotentialOperations.
                                        multiplyAndMaximizeUniformly(Arrays.asList(rootContraction), decision);
                            }
                            // TODO: @check. Finally, after decisionParents, the decision has to be maximized
                            chanceMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.
                                    maximize(chanceMarginalizedMaximizedPotential, decision)[0];
                            utilityMarginalizedMaximizedPotential = (TablePotential) DiscretePotentialOperations.
                                    maximize(decisionPolicyAsPotential[0], decision)[0];
                        }
                        // TODO: elaborate. Not last decision, root's probability part has to be updated. Also the utility one!
                        // TODO: though nothing is said in nilsson2000 about the utilityPart. Aparently their option
                        // TODO: is to calculate all the policies and the calculate the EU...
                        /*
                        In the LIMID version of an ID, every time a policy is calculated,
                        in every clique that contains the family of the decision being treated,
                        this policy, as a potential, is multiplied in the probability part of the clique

                        The policy as a potential is basically a potential where for every configuration of the
                        father of the decision, wherever the decision is optimal, the value is 1.0, being the value
                        0.0 in any other configuration. */
                        else {
                            // variable to store temporarily the chance prior potentials by type
                            TablePotential cliqueChancePriorPotential = null;
                            TablePotential cliqueUtilityPriorPotential = null;
                            // The method multiplyAndMaximizeUniformly
                            // has calculated the optimum policies for all the fathers of decisions, and
                            // as we are multiplying this potential in the present root
                            // Its prior potentials are split
                            for (TablePotential cliquePriorPotential : priorPotentials) { //.clique
                                // And if they are not utility potentials
                                if (cliquePriorPotential.getPotentialRole() != PotentialRole.UTILITY) {
                                    // they are temporarily stored in a list
                                    cliqueChancePriorPotential = new TablePotential(cliquePriorPotential);
                                } else {
                                    cliqueUtilityPriorPotential = new TablePotential(cliquePriorPotential);
                                }
                            }
                            // This root clique will be the last clique to be visited again from
                            // another trail if any other clique acts as root. So we have to put on it the
                            // utility already calculated, as it will not be brought from the original priorPotentials
                            // again if it is located further in the trail.
                            // The potentials are removed from the prior potentials
                            priorPotentials  = new ArrayList<> (); //clique.
                            // The policy is "transformed" into a potential
                            decisionPolicyAsPotential = DiscretePotentialOperations.
                                    multiplyAndMaximizeUniformly(Arrays.asList(rootContraction), decision);
                            // The probability prior potential, if any, is added multiplied by the policy as a potential
                            if (cliqueChancePriorPotential != null) {
                                priorPotentials.add(DiscretePotentialOperations.
                                        multiply(Arrays.asList(cliqueChancePriorPotential, decisionPolicyAsPotential[1]))); //clique.
                            }
                            // If they where not probability prior potentials, the calculated potential is added itself
                            else {
                                priorPotentials.add(decisionPolicyAsPotential[1]); //clique.
                            }
                            // The utility prior potential, if any, is restored
                            if (cliqueUtilityPriorPotential != null) {
                                priorPotentials.add(cliqueUtilityPriorPotential); //clique.
                            }
                        }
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
                    if (chanceMarginalizedMaximizedPotential != null && utilityMarginalizedMaximizedPotential != null) {
                        upgoingMessage.set(utilityPotentialPosition, DiscretePotentialOperations.divide(utilityMarginalizedMaximizedPotential,
                                chanceMarginalizedMaximizedPotential));
                    } else {
                        // no action required as it was already set
                        // upgoingMessage.set(utilityPotentialPosition, utilityMarginalizedMaximizedPotential);
                    }
                    // Should it happen that there was not utility potential in the potentials of the clique,
                    // some information of the new utility potential may be lost
                    // If the utility has lost its role (when there was not a utility present in the potentials)
                    if (utilityMarginalizedMaximizedPotential != null) {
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
                        else {
                            checkUtilityVariable(upgoingMessage.get(utilityPotentialPosition));
                        }
                    }
                }
                // If we are dealing with the root clique, we have to store global the utility,
                else {
                    // when this is not a LIMID because the LIMID during all the process has several
                    // roots or when it is the LIMID and the decision being treated is the last one
                    if (!isLIMID) {
                        // TODO: check. It is OK, it's difficult to know sometimes which is the last decision...
                        // Situation: two decisions in the same clique...
                        // So it will be stored no matter when in LIMIDs also, and the last one will be the valid one...
                        clusterForest.setGlobalUtility(utilityMarginalizedMaximizedPotential);
                    } else if (clusterForest.getIsLastDecision()) {
/*                       TablePotential globalUtility;
                        //TablePotential allUtilities = DiscretePotentialOperations.sum(getPreviousUtilities());
                        List<TablePotential> allPolicies = clusterForest.getPolicies();

                        allPolicies.addAll(getPreviousUtilities());

                        globalUtility = DiscretePotentialOperations.multiply(allPolicies);


                        // We iterate over the variables that are to be eliminated, in order
                        for (Variable variable : globalUtility.getVariables()) {
                            // Should it be a decision variable
                            if (clusterForestDecisionVariables.contains(variable)) {
                                globalUtility = (TablePotential) DiscretePotentialOperations.maximize(globalUtility, variable)[0];

                            } else {
                                globalUtility = DiscretePotentialOperations.marginalize(globalUtility, variable);
                            }
                        }



                        clusterForest.setGlobalUtility(globalUtility);*/

                        clusterForest.setGlobalUtility(utilityMarginalizedMaximizedPotential);

                    }
                }
            }
        }
        // We are not dealing with decision or utilities
        else {
            upgoingMessage.add(utilityPotentialPosition, null);
        }

        // TODO: @check If we are dealing with a LIMID, the decision has become a "chance" variable
        // TODO: @check So this "decisions" will be maximized not marginalized
        clusterForest.addDecisionRootAlredyTreatedVariable(clusterForest.getDecisionRootBeingTreatedVariable());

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

    private List<TablePotential> getPreviousUtilities() {
        return clusterForest.getAllPreviousUtilities();
    }


    private List<ClusterOfVariables> getLIMIDtrail() {
        // Variable to store the trail to be returned
        List<ClusterOfVariables> trail = new ArrayList<>();
        //If this is the first decision, all the messages from all the cliques must be collected.
        if (clusterForest.getIsFirstDecision()) {
            // Children
            trail = getChildren();
            // Parents
            trail.addAll(getParents());
            // Already visited cliques are removed
            trail.removeAll(clusterForest.getVisitedCliques());
        } else {
            /*
            If we are not dealing with the root clique, we need to look for the (unique) path to the previous clique.
            This path will be followed to pull the messages from the old root. Only this path cliques will see their
            upgoingMessages emptied. The other messages received by the new root will be kept to be combined will the
            ones received from the old root. All the previous, should the path have not been calculated already.
            This part recursively is not done "recursively", so the path is calculated in only one step.
            */

            // We look for the trail from this to the previous root
            trail = getPath(this, clusterForest.getPreviousRoot());

            // Previous messages are deleted
            if (!clusterForest.isPathCalculated() && !clusterForest.getIsFirstDecision() && !trail.isEmpty()) {
                deletePreviousMessages(trail);
                // We flag the path as calculated
                clusterForest.setPathCalculated(true);
            }

            // and we remove this
            trail.remove(this);

            // We retain only the first node of the list to pursue the recursivity to work,
            // mostly regarding the separators
            if (!trail.isEmpty()) {
                trail = trail.subList(0, 1);
            }
        }
        // The calculated trail is returned
        return trail;
    }

    /**
     * The trail that will be followed in the second and subsequent decisions in a LIMID, has to seen its
     * messages boxes emptied. Because the implementation of the algorithm to solve the LIMID version of an ID
     * can modify the potentials of the cliques acting as nodes, and because several nodes can act as cliques during
     * the inference, they cannot be used the posterior potential as a value for the second and subsequent cycles in
     * SPU. Therefore, a variable previousMessages is used in order to retain the values of the potentials received
     * by a clique. This value will be emptied when the clique is part of the trail of any cycle after the first one.
     * But there are cases (nilsson2000, fig. 9) in which the path can have cliques that are part of other paths
     * -NB. in the junction trees of the LIMID version of an ID there are no directions in the links.
     * So, in order to program this part, the previousMessage variable will be a HashMap which will indicate
     * not only the potentials received by the clique from other cliques but also which clique sent those potentials.
     * With that information, they will be emptied only the potentials received from those cliques that are
     * also part of the trail, and no other information will be deleted.
     *
     * @param trail The trail to be followed in the LIMID after the first decision has been considered
     */
    private void deletePreviousMessages(List<ClusterOfVariables> trail) {
        // If we are not in the first decision, in which step all nodes are visited, in the path to be visited,
        // in all the cliques but the old root (the last clique in the path), the previous
        // messages have to emptied, so the cliques can store the new values. Sometimes, a path can be
        // went through twice but with an start further than in previous steps
        List<ClusterOfVariables> keysToRemoved;
        for (ClusterOfVariables clique : trail) {
            //if (!(clique.getName().compareTo(clusterForest.getDecisionRootBeingTreated().getName()) == 0) &&
            //        !(clique.getName().compareTo(clusterForest.getPreviousRoot().getName()) == 0)) {
                keysToRemoved = new ArrayList<>();
                for (ClusterOfVariables potentialsKey : clique.previousMessage.keySet()) {
                    if (trail.contains(potentialsKey)) {
                        keysToRemoved.add(potentialsKey);
                    }
                }
                for (ClusterOfVariables keyToBeRemoved : keysToRemoved) {
                    clusterForest.addPreviousMessageToBeDeleted(clique,keyToBeRemoved);
                }
            //}
        }
    }


    private List<ClusterOfVariables> getLIMIDtrailRefinedAlgorithm() {
        // Variable to store the trail to be returned
        List<ClusterOfVariables> trail = null;
        //If this is the first decision, all the messages from all the cliques must be collected.

        if (clusterForest.getPreviousRoot() != null) {
            if (clusterForest.getPreviousRoot().getName().compareTo(this.getName()) == 0) {
                trail = new ArrayList<>();
            }
        }
        if (trail == null) {
            // Children
            trail = getChildren();
            // Parents
            trail.addAll(getParents());
            // Already visited cliques are removed
            trail.removeAll(clusterForest.getVisitedCliques());
        }
        // If there are any cliques in the trail, we continue the process
        if (!trail.isEmpty()) {
            // Also, when we are dealing with any "root", we need to check if we can avoid the messages from any
            // of its neighbours. This happens with if the intersection of the root with any of its neighbours
            // is a subset of the parents of de decision being treated in the SPU algorithm.
            List<ClusterOfVariables> cliquesToBeRemoved = new ArrayList<>();
            if (clusterForest.getDecisionRootBeingTreated().getName().compareTo(this.getName()) == 0) {
                for (ClusterOfVariables clusterOfVariables : trail) {
                    if (clusterIntersectionsSubsetParentDecision(clusterOfVariables)) {
                        cliquesToBeRemoved.add(clusterOfVariables);
                    }
                }
            } else {
                // If there are any cliques with the previous message not empty, the information of that trail is
                // already there, so it can be omitted
                if (clusterForest.getDecisionRootTreated().contains(this)) {
                    cliquesToBeRemoved.add(this);
                    trail = new ArrayList<>();
                }
            }
            if (cliquesToBeRemoved.size() > 0) {
                trail.removeAll(cliquesToBeRemoved);
            }
            // Previous messages are deleted
            if (!clusterForest.getIsFirstDecision() && !trail.isEmpty()) { // !clusterForest.isPathCalculated() &&
                // To delete previous message is necessary to take in count present clique also
                trail.add(this);
                // Previous messages are removed, if necessary
                deletePreviousMessages(trail);
                // and after the previous messages have been removed, the present clique is removed from trail
                trail.remove(this);
                // We flag the path as calculated
                clusterForest.setPathCalculated(true);
            }
        }
        // The calculated trail is returned
        return trail;
    }

    private void checkUtilityVariable(TablePotential potential) {
        if (potential.getUtilityVariable() == null) {
            potential.setUtilityVariable(new Variable("U"));
        }
    }

    private void checkUtilityVariable(TablePotential utilityPotential, Variable utilityVariable) {
        // If the utility has lost its variable or its name has changed
        if (utilityVariable == null) {
            checkUtilityVariable(utilityPotential);
        } else if (utilityPotential.getUtilityVariable() == null ||
                (utilityVariable != null &&
                        utilityVariable.getName().compareTo(utilityPotential.getUtilityVariable().getName()) != 0)) {
            // The name from the previous one is taken
            utilityPotential.setUtilityVariable(utilityVariable);
        }
    }

    /**
     * This methods checks whether this clique is the closest to the root containing this decision or not.
     * @param variable A decision that belong to *this* clique
     * @return true if this clique is the closest to the root containing this decision, otherwise it returns false
     */
    private boolean variableClosestToRoot(Variable variable) {
        // By default, it is the closest to the root
        boolean closestToRoot = true;
        // We look for the trail from this to the root
        List<ClusterOfVariables> trail = getPath(this, clusterForest.getRootClusters().get(0));
        // If there any cliques in the trail (this clique might be the root itself)
        if (!trail.isEmpty()) {
            // we remove the clique that contains the decision
            trail.remove(this);
            // If there are any cliques left in trail
            if (!trail.isEmpty()) {
                // all of them are iterated
                for (int i = 0; i < trail.size() && closestToRoot ; i++) {
                    // and if any of them contains the decision variable, this decision
                    // is contained in other clique closer to the root
                    closestToRoot = !trail.get(i).getVariables().contains(variable);
                }
            }
        }
        // The calculated value is returned
        return closestToRoot;
    }

    /**
     * @param utilityPotential The utility potentials already summed up
     * @param variable (decision that is being eliminated)
     * @return A string with the decision and the value that maximizes the decision that is being removed in the ProbNet
     */
    private String getClusterOfVariablesPolicy(TablePotential utilityPotential, Variable variable) {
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
        // The calculated policy is returned
        return policy;
    }

    private boolean clusterIntersectionsSubsetParentDecision(ClusterOfVariables clusterOfVariables) {
        boolean trailBlocked = false;
        List<Variable> intersectionVariables;
        // If the clique received is among the root neighbours, maybe the messages from this trail are not necessary
        if (clusterForest.getDecisionRootBeingTreatedNeighbours().contains(clusterOfVariables)) {
            // Variables of the clique that is the present "root"
            intersectionVariables = clusterForest.getDecisionRootBeingTreated().getVariables();
            // And the retain only those that also appear in the clique being treated, that is neighbour of the root
            intersectionVariables.retainAll(clusterOfVariables.getVariables());
            // If the intersection is a subset of the parents of the decision of this step of the SPU,
            // the trail is blocked. Theorem 5 of nilsson2000.
            if (clusterForest.getDecisionRootBeingTreatedFamily().containsAll(intersectionVariables)) {
                trailBlocked = true;
            }
        }
        // Return if the trail should be blocked or not
        return trailBlocked;
    }

    /**
     * @param utilityPotential The utility potentials already summed up
     * @param variable (decision that is being eliminated)
     * @return A string with the decision and the value that maximizes the decision that is being removed in the ProbNet
     */
    // TODO: check policy calculation. It has to be in the clique closest to the root, it may be the root itself.
    // TODO: policiy = argmax (Di) SUM [dom(Ci)\Di] ϕCi * ψCi
    // TODO: NB: The utilityPotential received is already ϕCi * ψCi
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
        // The calculated policy is returned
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
                if (potential != null) {
                    if (potential.getPotentialRole() == potentialRole) {
                        potentialsByRole.add(potential);
                    }
                }
            }
        }
/*        if (potentialsByRole != null && potentialsByRole.size() == 0) {
            potentialsByRole = null;
        }*/
        return potentialsByRole;
    }

    /**
     * Sends a message to each child. The message is the multiplication of:
     * <code>priorPotentials, evidencePotentials</code> and the upgoing messages
     * from its other children
     * @param storageLevel The level of storage: no storage, medium or full
     */
    public void distributeEvidence (StorageLevel storageLevel, String networkType)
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
                potentials.addAll (otherChild.getUpgoingMessage (storageLevel,networkType));
            }
            child.setDowngoingPotential (DiscretePotentialOperations.multiplyAndMarginalize (potentials,
                    child.getSeparatorVariables ()));
            child.setPosteriorPotential (child.getPosteriorPotential (storageLevel,networkType));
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
    protected Potential getDowngoingPotential (ClusterOfVariables child, StorageLevel storageLevel, String networkType)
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
            potentials.addAll (otherChild.getUpgoingMessage (storageLevel,networkType));
        }
        return PotentialOperations.multiplyAndMarginalize (potentials,
                child.getSeparatorVariables ());
    }

    /**
     * @param storageLevel <code>int</code>.
     * @return posteriorPotential <code>Potential</code>.
     */
    // a.m. public TablePotential getPosteriorPotential (StorageLevel storageLevel)
    public List<TablePotential> getPosteriorPotential (StorageLevel storageLevel, String networkType)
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
            potentials.addAll (child.collectEvidence (storageLevel,networkType,null));
        }
        // a.m. return DiscretePotentialOperations.multiply (potentials);
        return Arrays.asList(DiscretePotentialOperations.multiply(potentials));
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
    public List<TablePotential> getUpgoingMessage (StorageLevel storageLevel, String networkType)
    // [a.m.] public TablePotential getUpgoingMessage (StorageLevel storageLevel)
    {
        if (upgoingMessage != null)
        {
            return upgoingMessage;
        }
        return collectEvidence (storageLevel,networkType,null);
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

    /** @return <code>a list of ClusterOfVariables</code> if it exists a directed path from clique1 to clique2
     * or viceversa with a criterion to go from a node to another. If there exists, the path will include
     * both clique1 and clique2.
     * @precondition <code>clique1</code> and <code>clique2</code> belongs to this
     * graph. Otherwise this method always returns <code>an empty list</code>.
     * @param clique1 <code>The first clique</code>.
     * @param clique2 <code>The second clique</code>.
     * method returns <code>a list of ClusterOfVariables</code> only if there is a directed path;
     * otherwise, this method returns <code>an empty list</code> if there is no path.*/
    private List<ClusterOfVariables> getPath(ClusterOfVariables clique1, ClusterOfVariables clique2) {
        List<List<ClusterOfVariables>> paths = new ArrayList<>();
        // This method would look for any path. It is not tested, but should work for
        // non-directed networks.
        allPathsRecursive(clique1, clique2, paths, new LinkedHashSet<ClusterOfVariables>(), true);
        // As we are working with a directed graph, only one path can be returned.
        List<ClusterOfVariables> path = paths.get(0);
        if (path == null) {
            path = new ArrayList<>();
        }
        return path;
    }

    // so far this dude ignore's cycles.
    private void allPathsRecursive (ClusterOfVariables current, ClusterOfVariables destination,
                                    List<List<ClusterOfVariables>> paths, LinkedHashSet<ClusterOfVariables> path, boolean directed) {

        path.add(current);

        if (current == destination) {
            paths.add(new ArrayList<>(path));
            path.remove(current);
            return;
        }

        final Set<ClusterOfVariables> edges = new HashSet<>();
        // List for the neighbours
        List<ClusterOfVariables> neighbours = new ArrayList<>();
        // The neighbours are chosen depending on the type of graph
        if (directed) {
            neighbours.addAll(current.getParents());
            neighbours.addAll(current.getChildren());
        } else {
            neighbours.addAll(current.getSiblings());
        }
        // To avoid repetitions
        for (ClusterOfVariables neighbour : neighbours) {
            if (!edges.contains(neighbour)) {
                edges.add(neighbour);
            }
        }
        // The neighbours are iterated over
        for (ClusterOfVariables t : edges) {
            if (!path.contains(t)) {
                allPathsRecursive (t, destination, paths, path, directed);
            }
        }

        path.remove(current);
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
                if (pp != null) {
                    out.append(pp.toShortString());
                    out.append(" * ");
                }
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
        if (upgoingMessage != null && upgoingMessage.size () > 0)
        {
            // [a.m.] 
            /*
        	out.append("Upgoing message: ");
            out.append(upgoingMessage.toShortString ());
             */
            for (TablePotential um : upgoingMessage) {
                if (um != null) {
                    out.append(um.toShortString());
                    out.append(" * ");
                }
            }

            out.append(" - ");
        }
        if (downgoingMessage != null && downgoingMessage.size () > 0)
        {
            // [a.m.]
            /*
        	out.append("Downgoing message: ");
            out.append(downgoingMessage.toShortString ());
            */
            for (TablePotential dm : downgoingMessage) {
                if (dm != null) {
                    out.append(dm.toShortString());
                    out.append(" * ");
                }
            }

            out.append(" - ");
        }
        return out.toString ();
    }

}
